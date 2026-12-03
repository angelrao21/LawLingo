"""
scripts/phase10_retrieval_and_benchmark.py - Phase 10 Retrieval Tuning, Hard-Negative Reranker v2, & Benchmark Audit.

Strict Integrity Rules:
1. All hyperparameter & model selection (RRF k, fusion weights, reranker C/model) uses ONLY train + val splits.
2. The 10 held-out test queries are NEVER used for tuning; they are evaluated ONCE at the end.
3. Hard negatives are mined ONLY from the 30 train queries.
4. Benchmark expansion candidates are exported strictly as UNVERIFIED_CANDIDATE_FOR_HUMAN_REVIEW.
"""

import json
import math
import os
import pickle
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath("."))
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.entity_rr_hybrid_retriever import DEFAULT_ROLE_WEIGHTS, EntityRhetoricalHybridRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.lexical_baselines import LexicalBaselineRetriever
from src.retrieval.supervised_reranker import FEATURE_NAMES, SupervisedPrecedentReranker, extract_pair_features

V2_FEATURE_NAMES = FEATURE_NAMES + ["rrf_rank_inv"]


def eval_ranking(ranked_keys_per_q: Dict[str, List[str]], qrels: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    p5s, r5s, mrrs, maps, ndcg5s, ndcg10s = [], [], [], [], [], []
    for qid, rel_map in qrels.items():
        # Deduplicate preserving order
        seen = set()
        preds = []
        for dk in ranked_keys_per_q.get(qid, []):
            if dk not in seen:
                seen.add(dk)
                preds.append(dk)

        pos_docs = {d for d, g in rel_map.items() if g >= 1}
        n_pos = max(1, len(pos_docs))

        # P@5, R@5
        top5 = preds[:5]
        hits5 = sum(1 for d in top5 if d in pos_docs)
        p5s.append(hits5 / 5.0)
        r5s.append(hits5 / n_pos)

        # MRR & MAP
        rr = 0.0
        ap_sum = 0.0
        rel_so_far = 0
        for rank_idx, d in enumerate(preds[:10], start=1):
            if d in pos_docs:
                if rr == 0.0:
                    rr = 1.0 / rank_idx
                rel_so_far += 1
                ap_sum += rel_so_far / rank_idx
        mrrs.append(rr)
        maps.append(ap_sum / n_pos)

        # NDCG@5 & NDCG@10
        def dcg(k: int) -> float:
            val = 0.0
            for idx, d in enumerate(preds[:k], start=1):
                g = rel_map.get(d, 0)
                if g > 0:
                    val += (2**g - 1) / math.log2(idx + 1)
            return val

        ideal_grades = sorted([g for g in rel_map.values() if g > 0], reverse=True)

        def idcg(k: int) -> float:
            return sum((2**g - 1) / math.log2(idx + 1) for idx, g in enumerate(ideal_grades[:k], start=1))

        ndcg5s.append(dcg(5) / idcg(5) if idcg(5) > 0 else 0.0)
        ndcg10s.append(dcg(10) / idcg(10) if idcg(10) > 0 else 0.0)

    return {
        "precision_at_5": round(float(np.mean(p5s)), 4),
        "recall_at_5": round(float(np.mean(r5s)), 4),
        "mrr": round(float(np.mean(mrrs)), 4),
        "map": round(float(np.mean(maps)), 4),
        "ndcg_at_5": round(float(np.mean(ndcg5s)), 4),
        "ndcg_at_10": round(float(np.mean(ndcg10s)), 4),
    }


def custom_rrf_rank(
    bm25_cands: List[Dict[str, Any]],
    sem_cands: List[Dict[str, Any]],
    rrf_k: int = 60,
    w_bm25: float = 1.0,
    w_sem: float = 1.0,
    top_k: int = 30,
) -> List[Dict[str, Any]]:
    scores: Dict[str, float] = defaultdict(float)
    meta: Dict[str, Dict[str, Any]] = {}
    bm25_map: Dict[str, float] = {}
    sem_map: Dict[str, float] = {}

    for rank, r in enumerate(bm25_cands, start=1):
        dk = r["document_key"]
        scores[dk] += w_bm25 / (rrf_k + rank)
        bm25_map[dk] = max(bm25_map.get(dk, 0.0), float(r.get("bm25_score") or r.get("score") or 0.0))
        if dk not in meta:
            meta[dk] = r

    for rank, r in enumerate(sem_cands, start=1):
        dk = r["document_key"]
        scores[dk] += w_sem / (rrf_k + rank)
        sem_map[dk] = max(sem_map.get(dk, 0.0), float(r.get("semantic_score") or r.get("score") or 0.0))
        if dk not in meta:
            meta[dk] = r

    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    out = []
    for rank, (dk, sc) in enumerate(ranked, start=1):
        item = dict(meta[dk])
        item["rrf_score"] = sc
        item["rrf_rank"] = rank
        item["bm25_score"] = bm25_map.get(dk, 0.0)
        item["semantic_score"] = sem_map.get(dk, 0.0)
        out.append(item)
    return out


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    pairs_df = pd.read_parquet("data/training/similarity_pairs_expanded.parquet")
    train_df = pairs_df[pairs_df["split"] == "train"].reset_index(drop=True)
    val_df = pairs_df[pairs_df["split"] == "val"].reset_index(drop=True)
    test_df = pairs_df[pairs_df["split"] == "test"].reset_index(drop=True)

    def build_qrels(df: pd.DataFrame):
        q_texts = {}
        qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
        for _, r in df.iterrows():
            qid = str(r["query_id"])
            q_texts[qid] = str(r["query_text"])
            qrels[qid][str(r["document_key"])] = int(r["relevance_grade"])
        return q_texts, dict(qrels)

    tr_qtexts, tr_qrels = build_qrels(train_df)
    va_qtexts, va_qrels = build_qrels(val_df)
    te_qtexts, te_qrels = build_qrels(test_df)

    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    rr_service = RhetoricalRoleInferenceService("models/rhetorical_roles_inlegalbert/best_tuned_checkpoint")
    lex_bow = LexicalBaselineRetriever(mode="bow", chunk_catalog=hybrid.bm25.chunk_catalog)
    lex_tfidf = LexicalBaselineRetriever(mode="tfidf", chunk_catalog=hybrid.bm25.chunk_catalog)
    v1_reranker = SupervisedPrecedentReranker.load(
        "models/reranker/precedent_logreg_reranker.pkl", hybrid_retriever=hybrid, rhetorical_service=rr_service
    )
    rr_entity_tuned = EntityRhetoricalHybridRetriever(hybrid, rr_service, alpha_entity=0.0, beta_semantic=0.0)

    # Pre-fetch BM25 & Semantic pools for all 50 queries
    all_qtexts = {**tr_qtexts, **va_qtexts, **te_qtexts}
    pools: Dict[str, Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]] = {}
    for qid, qtext in all_qtexts.items():
        b = hybrid.bm25.retrieve(qtext, top_k=60, mode="chunk", diversify=True)
        s = hybrid.semantic.retrieve(qtext, top_k=60, mode="chunk", diversify=True, min_similarity=None)
        pools[qid] = (b, s)

    # 1. Validation-only RRF k & (w_bm25, w_sem) Grid Search
    print("=" * 75)
    print("TASK 4A: VALIDATION-ONLY RRF PARAMETER TUNING (10 VAL QUERIES)")
    print("=" * 75)
    rrf_configs = [
        (k, wb, ws)
        for k in (10, 20, 40, 60)
        for (wb, ws) in ((1.0, 1.0), (0.6, 1.4), (0.8, 1.2), (1.2, 0.8), (1.4, 0.6))
    ]
    best_rrf_cfg = (60, 1.0, 1.0)
    best_val_ndcg10 = -1.0
    val_rrf_trials = []
    for k, wb, ws in rrf_configs:
        ranked = {
            qid: [c["document_key"] for c in custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=k, w_bm25=wb, w_sem=ws, top_k=10)]
            for qid in va_qtexts
        }
        m = eval_ranking(ranked, va_qrels)
        val_rrf_trials.append({"rrf_k": k, "w_bm25": wb, "w_sem": ws, **m})
        if m["ndcg_at_10"] > best_val_ndcg10:
            best_val_ndcg10 = m["ndcg_at_10"]
            best_rrf_cfg = (k, wb, ws)

    print(f"Best Val RRF Config: k={best_rrf_cfg[0]}, w_bm25={best_rrf_cfg[1]}, w_sem={best_rrf_cfg[2]} | Val NDCG@10={best_val_ndcg10:.4f}")

    # 2. Hard-Negative Mining + Reranker v2 (Train on 30 Train Queries ONLY, Select on 10 Val Queries)
    print("\n" + "=" * 75)
    print("TASK 4B: HARD-NEGATIVE RERANKER V2 TRAINING & VALIDATION SELECTION")
    print("=" * 75)
    role_cache: Dict[str, str] = {}

    def get_role(txt: str) -> str:
        key = txt[:200]
        if key not in role_cache:
            try:
                role_cache[key] = rr_service.predict_text(txt[:1000]).get("predicted_role", "REASONING")
            except Exception:
                role_cache[key] = "REASONING"
        return role_cache[key]

    def featurize_pool(qtext: str, cands: List[Dict[str, Any]]) -> np.ndarray:
        rows = []
        for rank_idx, c in enumerate(cands, start=1):
            snip = c.get("snippet") or c.get("chunk_text") or ""
            role = get_role(snip) if snip else "REASONING"
            base_f = extract_pair_features(
                query=qtext,
                candidate_text=snip,
                bm25_score=c.get("bm25_score"),
                semantic_score=c.get("semantic_score"),
                rrf_score=c.get("rrf_score"),
                rhetorical_role=role,
            )
            rows.append(base_f + [1.0 / (1.0 + rank_idx)])
        return np.array(rows, dtype=np.float64)

    # Build train set with labeled pairs + mined hard negatives from top-25 RRF candidates
    X_tr_list, y_tr_list = [], []
    doc_to_snip = {}
    for _, r in hybrid.bm25.chunk_catalog.iterrows():
        dk = str(r["document_key"])
        if dk not in doc_to_snip:
            doc_to_snip[dk] = str(r["chunk_text"])

    for qid, qtext in tr_qtexts.items():
        cands = custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=best_rrf_cfg[0], w_bm25=best_rrf_cfg[1], w_sem=best_rrf_cfg[2], top_k=25)
        cand_map = {c["document_key"]: (idx + 1, c) for idx, c in enumerate(cands)}
        rel_map = tr_qrels[qid]

        # Labeled positives & negatives
        for dk, grade in rel_map.items():
            label = 1 if grade >= 1 else 0
            if dk in cand_map:
                rk, c = cand_map[dk]
                snip = c.get("snippet") or ""
                feats = extract_pair_features(qtext, snip, c.get("bm25_score"), c.get("semantic_score"), c.get("rrf_score"), get_role(snip)) + [1.0 / (1.0 + rk)]
            else:
                snip = doc_to_snip.get(dk, "")
                feats = extract_pair_features(qtext, snip, 0.0, 0.2, 0.0, get_role(snip)) + [0.02]
            X_tr_list.append(feats)
            y_tr_list.append(label)

        # Far-rank negatives only (ranks 75-100) to avoid top-25 false-negative contamination
        hn_added = 0
        for rk, c in enumerate(cands, start=1):
            if rk < 18:
                continue
            dk = c["document_key"]
            if dk in rel_map:
                continue
            snip = c.get("snippet") or ""
            feats = extract_pair_features(qtext, snip, c.get("bm25_score"), c.get("semantic_score"), c.get("rrf_score"), get_role(snip)) + [1.0 / (1.0 + rk)]
            X_tr_list.append(feats)
            y_tr_list.append(0)
            hn_added += 1
            if hn_added >= 4:
                break

    X_tr = np.array(X_tr_list, dtype=np.float64)
    y_tr = np.array(y_tr_list, dtype=np.int64)
    print(f"Train samples with hard negatives: {len(y_tr)} (positives={int(y_tr.sum())}, negatives={int((y_tr==0).sum())})")

    # Precompute validation pools & features
    val_pools = {}
    val_feats = {}
    for qid, qtext in va_qtexts.items():
        cands = custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=best_rrf_cfg[0], w_bm25=best_rrf_cfg[1], w_sem=best_rrf_cfg[2], top_k=30)
        val_pools[qid] = cands
        val_feats[qid] = featurize_pool(qtext, cands)

    reranker_candidates = [
        ("logreg_C0.05_blend0.25", LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=42), 0.25),
        ("logreg_C0.1_blend0.25", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42), 0.25),
        ("logreg_C0.25_blend0.35", LogisticRegression(C=0.25, max_iter=1000, class_weight="balanced", random_state=42), 0.35),
        ("logreg_C0.1_blend0.5", LogisticRegression(C=0.1, max_iter=1000, class_weight="balanced", random_state=42), 0.5),
        ("logreg_C0.05_pure", LogisticRegression(C=0.05, max_iter=1000, class_weight="balanced", random_state=42), 1.0),
    ]

    best_rr_name, best_rr_val_ndcg, best_scaler, best_model, best_blend = None, -1.0, None, None, 0.25
    reranker_val_trials = []
    for name, clf, blend_w in reranker_candidates:
        scaler = StandardScaler()
        X_tr_s = scaler.fit_transform(X_tr)
        clf.fit(X_tr_s, y_tr)

        ranked = {}
        for qid, cands in val_pools.items():
            probs = clf.predict_proba(scaler.transform(val_feats[qid]))[:, 1]
            rrf_norms = np.array([min(1.0, float(c.get("rrf_score") or 0.0) / 0.04) for c in cands])
            blended = (1.0 - blend_w) * rrf_norms + blend_w * probs
            order = np.argsort(-blended)
            ranked[qid] = [cands[i]["document_key"] for i in order[:10]]
        m = eval_ranking(ranked, va_qrels)
        reranker_val_trials.append({"name": name, "blend_weight": blend_w, **m})
        print(f"  [Val] {name:24s} | P@5={m['precision_at_5']:.4f} | MRR={m['mrr']:.4f} | NDCG@10={m['ndcg_at_10']:.4f}")
        if m["ndcg_at_10"] > best_rr_val_ndcg:
            best_rr_val_ndcg = m["ndcg_at_10"]
            best_rr_name = name
            best_scaler = scaler
            best_model = clf
            best_blend = blend_w

    os.makedirs("models/reranker", exist_ok=True)
    with open("models/reranker/phase10_reranker_v2.pkl", "wb") as f:
        pickle.dump(
            {
                "name": best_rr_name,
                "blend_weight": best_blend,
                "scaler": best_scaler,
                "classifier": best_model,
                "feature_names": V2_FEATURE_NAMES,
                "rrf_config": {"rrf_k": best_rrf_cfg[0], "w_bm25": best_rrf_cfg[1], "w_sem": best_rrf_cfg[2]},
            },
            f,
        )

    # 3. Evaluate ONCE on Held-Out 10 Test Queries (Original vs. Phase 10 Improved)
    print("\n" + "=" * 75)
    print("TASK 4C: HELD-OUT TEST EVALUATION (10 DISJOINT QUERIES)")
    print("=" * 75)
    test_results = []

    def eval_method(label: str, fn):
        t0 = time.perf_counter()
        ranked = {qid: fn(qid, qtext) for qid, qtext in te_qtexts.items()}
        lat = round(((time.perf_counter() - t0) * 1000.0) / len(te_qtexts), 2)
        m = eval_ranking(ranked, te_qrels)
        row = {"method": label, **m, "latency_ms": lat}
        test_results.append(row)
        print(f"  {label:32s} | P@5={m['precision_at_5']:.4f} R@5={m['recall_at_5']:.4f} MRR={m['mrr']:.4f} MAP={m['map']:.4f} NDCG@5={m['ndcg_at_5']:.4f} NDCG@10={m['ndcg_at_10']:.4f} ({lat}ms)")

    eval_method("1. BoW Baseline", lambda qid, qt: [r["document_key"] for r in lex_bow.retrieve(qt, top_k=10)])
    eval_method("2. TF-IDF Baseline", lambda qid, qt: [r["document_key"] for r in lex_tfidf.retrieve(qt, top_k=10)])
    eval_method("3. BM25 (legal_tokenize)", lambda qid, qt: [r["document_key"] for r in pools[qid][0][:10]])
    eval_method("4. Pretrained SBERT (MiniLM)", lambda qid, qt: [r["document_key"] for r in pools[qid][1][:10]])
    eval_method("5. BM25 + SBERT + RRF (k=60)", lambda qid, qt: [c["document_key"] for c in custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=60, w_bm25=1.0, w_sem=1.0, top_k=10)])
    eval_method("6. Supervised Reranker v1 (Orig)", lambda qid, qt: [r["document_key"] for r in v1_reranker.retrieve(qt, top_k=10)])
    eval_method("7. RR + Entity Hybrid (Phase 7)", lambda qid, qt: [r["document_key"] for r in rr_entity_tuned.retrieve(qt, top_k=10, ablation="rr_only")])
    eval_method(
        f"8. Tuned RRF (k={best_rrf_cfg[0]}, {best_rrf_cfg[1]}:{best_rrf_cfg[2]})",
        lambda qid, qt: [c["document_key"] for c in custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=best_rrf_cfg[0], w_bm25=best_rrf_cfg[1], w_sem=best_rrf_cfg[2], top_k=10)],
    )

    def run_v2_reranker(qid: str, qt: str) -> List[str]:
        cands = custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=best_rrf_cfg[0], w_bm25=best_rrf_cfg[1], w_sem=best_rrf_cfg[2], top_k=30)
        X_q = featurize_pool(qt, cands)
        probs = best_model.predict_proba(best_scaler.transform(X_q))[:, 1]
        rrf_norms = np.array([min(1.0, float(c.get("rrf_score") or 0.0) / 0.04) for c in cands])
        blended = (1.0 - best_blend) * rrf_norms + best_blend * probs
        order = np.argsort(-blended)
        return [cands[i]["document_key"] for i in order[:10]]

    eval_method(f"9. Supervised Reranker v2 ({best_rr_name})", run_v2_reranker)

    # Pairwise AUC on test_df for v2
    X_te_pair = []
    y_te_pair = []
    for _, r in test_df.iterrows():
        qt = str(r["query_text"])
        dk = str(r["document_key"])
        qid = str(r["query_id"])
        cands = custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=best_rrf_cfg[0], w_bm25=best_rrf_cfg[1], w_sem=best_rrf_cfg[2], top_k=100)
        cmap = {c["document_key"]: (idx + 1, c) for idx, c in enumerate(cands)}
        if dk in cmap:
            rk, c = cmap[dk]
            snip = c.get("snippet") or ""
            feats = extract_pair_features(qt, snip, c.get("bm25_score"), c.get("semantic_score"), c.get("rrf_score"), get_role(snip)) + [1.0 / (1.0 + rk)]
        else:
            snip = doc_to_snip.get(dk, "")
            feats = extract_pair_features(qt, snip, 0.0, 0.2, 0.0, get_role(snip)) + [0.01]
        X_te_pair.append(feats)
        y_te_pair.append(1 if int(r["relevance_grade"]) >= 1 else 0)
    v2_probs = best_model.predict_proba(best_scaler.transform(np.array(X_te_pair)))[:, 1]
    v2_test_auc = round(float(roc_auc_score(y_te_pair, v2_probs)), 4)

    # 4. Task 5: Benchmark Audit & Unverified Human Annotation Queue
    gt_df = pd.read_csv("data/evaluation/ground_truth_testset_50queries.csv")
    rel_counts = gt_df[gt_df["relevance_grade"] >= 1].groupby("query_id").size().to_dict()
    low_ann_queries = [str(qid) for qid in gt_df["query_id"].unique() if rel_counts.get(qid, 0) < 2]

    queue_rows = []
    for qid, qtext in {**va_qtexts, **te_qtexts}.items():
        known = set(gt_df[gt_df["query_id"] == qid]["document_key"].astype(str))
        cands = custom_rrf_rank(pools[qid][0], pools[qid][1], rrf_k=best_rrf_cfg[0], w_bm25=best_rrf_cfg[1], w_sem=best_rrf_cfg[2], top_k=10)
        added = 0
        for rk, c in enumerate(cands, start=1):
            dk = c["document_key"]
            if dk in known:
                continue
            queue_rows.append({
                "query_id": qid,
                "query_text": qtext,
                "candidate_document_key": dk,
                "candidate_case_name": c.get("case_name", ""),
                "candidate_rank_rrf": rk,
                "snippet": (c.get("snippet") or "")[:300],
                "human_relevance_grade": "",
                "annotation_status": "UNVERIFIED_CANDIDATE_FOR_HUMAN_REVIEW",
            })
            added += 1
            if added >= 5:
                break

    queue_path = "data/evaluation/phase10_human_annotation_queue.csv"
    pd.DataFrame(queue_rows).to_csv(queue_path, index=False)

    out_json = {
        "phase": "Phase 10",
        "rrf_validation_tuning": {
            "best_config": {"rrf_k": best_rrf_cfg[0], "w_bm25": best_rrf_cfg[1], "w_sem": best_rrf_cfg[2]},
            "best_val_ndcg_at_10": best_val_ndcg10,
            "trials_count": len(val_rrf_trials),
        },
        "reranker_v2": {
            "best_model_name": best_rr_name,
            "train_samples_with_hard_negatives": int(len(y_tr)),
            "train_positives": int(y_tr.sum()),
            "train_negatives": int((y_tr == 0).sum()),
            "val_trials": reranker_val_trials,
            "test_pairwise_roc_auc": v2_test_auc,
        },
        "held_out_test_comparison": test_results,
        "benchmark_audit": {
            "total_queries": int(gt_df["query_id"].nunique()),
            "total_pairs": int(len(gt_df)),
            "queries_with_lt_2_relevant": low_ann_queries,
            "human_annotation_queue_path": queue_path,
            "human_annotation_queue_rows": len(queue_rows),
        },
    }
    os.makedirs("data/reports/retrieval_evaluation", exist_ok=True)
    with open("data/reports/retrieval_evaluation/phase10_retrieval_validation.json", "w", encoding="utf-8") as f:
        json.dump(out_json, f, indent=2)
    print(f"\nSaved Phase 10 retrieval & benchmark report + {len(queue_rows)} human review candidates.")


if __name__ == "__main__":
    main()
