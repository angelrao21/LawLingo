"""
run_phase7_validation.py - Phase 7 Research Innovation & Experimental Validation.

1. Tunes EntityRhetoricalHybridRetriever (alpha_entity, beta_semantic) strictly on the
   10-query VALIDATION split (0 test-set leakage).
2. Evaluates all 7 NLP methods + ablations on the 10-query HELD-OUT TEST split.
3. Evaluates live Gemini (gemini-3-flash-preview, timeout=60s) on the exact same 10 held-out
   test queries, strictly separating fully-live ('live_llm') queries from partial/fallback queries.
4. Performs per-query error analysis and saves phase7_research_validation.json,
   plus updates phase3_nlp_benchmark.json and phase4_nlp_vs_llm_comparison.json.
"""

import json
import math
import os
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.evaluate_phase3_retrieval import dcg_at_k, evaluate_method
from src.llm.client import LLMClient
from src.llm.pipeline import LLMSearchPipeline
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.entity_rr_hybrid_retriever import EntityRhetoricalHybridRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.lexical_baselines import LexicalBaselineRetriever
from src.retrieval.supervised_reranker import SupervisedPrecedentReranker


def tune_on_validation(
    hybrid: HybridRetriever,
    rr_service: RhetoricalRoleInferenceService,
    val_df: pd.DataFrame,
) -> Tuple[Dict[str, float], List[Dict[str, Any]]]:
    print("=" * 75)
    print("1. VALIDATION-ONLY HYPERPARAMETER TUNING (10 VAL QUERIES, ZERO TEST LEAKAGE)")
    print("=" * 75)

    alphas = [0.0, 0.004, 0.008, 0.012, 0.020]
    betas = [0.0, 0.005, 0.010, 0.015]
    trials = []
    best_cfg = {"alpha_entity": 0.012, "beta_semantic": 0.015}
    best_score = (-1.0, -1.0)

    for a in alphas:
        for b in betas:
            ret = EntityRhetoricalHybridRetriever(
                hybrid_retriever=hybrid,
                rhetorical_service=rr_service,
                alpha_entity=a,
                beta_semantic=b,
            )
            res = evaluate_method(f"tune(a={a},b={b})", lambda q, top_k: ret.retrieve(q, top_k=top_k, ablation="full"), val_df)
            trials.append({
                "alpha_entity": a,
                "beta_semantic": b,
                "val_P@5": res["P@5"],
                "val_R@5": res["R@5"],
                "val_MRR": res["MRR"],
                "val_NDCG@5": res["NDCG@5"],
            })
            key = (res["NDCG@5"], res["MRR"])
            if key > best_score:
                best_score = key
                best_cfg = {"alpha_entity": a, "beta_semantic": b}

    print(f"Best Validation Config: {best_cfg} -> Val NDCG@5={best_score[0]:.4f}, Val MRR={best_score[1]:.4f}")
    return best_cfg, trials


def eval_per_query(
    name: str,
    retrieve_fn,
    queries_df: pd.DataFrame,
    k_values: tuple = (5, 10),
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    grouped = queries_df.groupby("query_id")
    per_query = []
    latencies = []

    for qid, group in grouped:
        q_text = str(group["query_text"].iloc[0])
        domain = str(group["domain"].iloc[0])
        rel_map = {str(r["document_key"]): int(r["relevance_grade"]) for _, r in group.iterrows()}
        relevant_docs = {dk for dk, g in rel_map.items() if g >= 1}
        if not relevant_docs:
            continue

        t0 = time.perf_counter()
        results = retrieve_fn(q_text, top_k=max(k_values))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies.append(elapsed_ms)

        retrieved_keys = []
        seen_dk = set()
        for r in results:
            dk = str(r["document_key"])
            if dk not in seen_dk:
                seen_dk.add(dk)
                retrieved_keys.append(dk)
        rel_grades = [rel_map.get(dk, 0) for dk in retrieved_keys]
        rel_binary = [1 if rel_map.get(dk, 0) >= 1 else 0 for dk in retrieved_keys]

        mrr = 0.0
        for idx, b in enumerate(rel_binary):
            if b == 1:
                mrr = 1.0 / (idx + 1)
                break

        hits = 0
        precisions = []
        for idx, b in enumerate(rel_binary):
            if b == 1:
                hits += 1
                precisions.append(hits / (idx + 1))
        ap = sum(precisions) / len(relevant_docs) if relevant_docs else 0.0
        ideal_grades = sorted(rel_map.values(), reverse=True)

        row = {
            "query_id": qid,
            "domain": domain,
            "query_text": q_text[:100],
            "num_relevant": len(relevant_docs),
            "hits_at_10": sum(rel_binary[:10]),
            "mrr": round(mrr, 4),
            "ap": round(ap, 4),
            "latency_ms": round(elapsed_ms, 2),
        }
        for k in k_values:
            idcg = dcg_at_k(ideal_grades, k)
            row[f"P@{k}"] = round(sum(rel_binary[:k]) / k, 4)
            row[f"R@{k}"] = round(sum(rel_binary[:k]) / len(relevant_docs), 4)
            row[f"NDCG@{k}"] = round(dcg_at_k(rel_grades, k) / idcg if idcg > 0 else 0.0, 4)
        per_query.append(row)

    agg = {
        "method": name,
        "num_queries": len(per_query),
        "MRR": round(float(np.mean([m["mrr"] for m in per_query])), 4) if per_query else 0.0,
        "MAP": round(float(np.mean([m["ap"] for m in per_query])), 4) if per_query else 0.0,
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
    }
    for k in k_values:
        agg[f"P@{k}"] = round(float(np.mean([m[f"P@{k}"] for m in per_query])), 4) if per_query else 0.0
        agg[f"R@{k}"] = round(float(np.mean([m[f"R@{k}"] for m in per_query])), 4) if per_query else 0.0
        agg[f"NDCG@{k}"] = round(float(np.mean([m[f"NDCG@{k}"] for m in per_query])), 4) if per_query else 0.0

    return agg, per_query


def main():
    pairs_df = pd.read_parquet("data/training/similarity_pairs_expanded.parquet")
    val_df = pairs_df[pairs_df["split"] == "val"][["query_id", "query_text", "domain", "document_key", "relevance_grade"]].copy()
    test_df = pairs_df[pairs_df["split"] == "test"][["query_id", "query_text", "domain", "document_key", "relevance_grade"]].copy()

    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    bow = LexicalBaselineRetriever.load_from_catalog(mode="bow")
    tfidf = LexicalBaselineRetriever.load_from_catalog(mode="tfidf")
    rr_service = RhetoricalRoleInferenceService("models/rhetorical_roles_inlegalbert/best_tuned_checkpoint")
    reranker = SupervisedPrecedentReranker.load(
        "models/reranker/precedent_logreg_reranker.pkl",
        hybrid_retriever=hybrid,
        rhetorical_service=rr_service,
    )

    # 1. Tune weights on validation split ONLY
    best_cfg, tuning_trials = tune_on_validation(hybrid, rr_service, val_df)
    tuned_innov = EntityRhetoricalHybridRetriever(
        hybrid_retriever=hybrid,
        rhetorical_service=rr_service,
        alpha_entity=best_cfg["alpha_entity"],
        beta_semantic=best_cfg["beta_semantic"],
    )

    # 2. Evaluate all 7 NLP methods + ablations on untouched 10-query test split
    print("\n" + "=" * 75)
    print("2. UNTOUCHED HELD-OUT TEST EVALUATION (7 NLP METHODS + ABLATIONS)")
    print("=" * 75)

    methods = [
        ("1. BoW Baseline", lambda q, top_k: bow.retrieve(q, top_k=top_k)),
        ("2. TF-IDF Baseline", lambda q, top_k: tfidf.retrieve(q, top_k=top_k)),
        ("3. BM25", lambda q, top_k: hybrid.bm25.retrieve(q, top_k=top_k, mode="chunk", diversify=True)),
        ("4. Pretrained SBERT", lambda q, top_k: hybrid.semantic.retrieve(q, top_k=top_k, mode="chunk", diversify=True, min_similarity=None)),
        ("5. BM25 + SBERT + RRF", lambda q, top_k: hybrid.retrieve(q, top_k=top_k, mode="chunk", diversify=True, min_similarity=None)),
        ("6. Supervised LR Reranker", lambda q, top_k: reranker.retrieve(q, top_k=top_k)),
        ("7. RR + Entity Hybrid (Tuned)", lambda q, top_k: tuned_innov.retrieve(q, top_k=top_k, ablation="full")),
        ("7a. Ablation: RR-Only Hybrid", lambda q, top_k: tuned_innov.retrieve(q, top_k=top_k, ablation="rr_only")),
        ("7b. Ablation: Entity-Only Hybrid", lambda q, top_k: tuned_innov.retrieve(q, top_k=top_k, ablation="entity_only")),
    ]

    nlp_results = []
    per_query_by_method: Dict[str, List[Dict[str, Any]]] = {}
    for name, fn in methods:
        agg, pq_rows = eval_per_query(name, fn, test_df)
        nlp_results.append(agg)
        per_query_by_method[name] = pq_rows
        print(
            f"  [{name:32s}] P@5={agg['P@5']:.4f} | R@5={agg['R@5']:.4f} | "
            f"MRR={agg['MRR']:.4f} | MAP={agg['MAP']:.4f} | NDCG@10={agg['NDCG@10']:.4f} | {agg['mean_latency_ms']:.1f}ms"
        )

    # 3. Live Gemini Evaluation with strict per-query mode separation
    print("\n" + "=" * 75)
    print("3. LIVE GEMINI (gemini-3-flash-preview) EVALUATION & MODE SEPARATION")
    print("=" * 75)
    llm_client = LLMClient(provider="gemini", model="gemini-3-flash-preview", timeout=60)
    llm_pipeline = LLMSearchPipeline(retriever=hybrid, llm_client=llm_client)
    llm_per_query_status: Dict[str, Dict[str, Any]] = {}

    def llm_fn(q_text: str, top_k: int = 10):
        time.sleep(2.0)
        res = llm_pipeline.retrieve_precedents(query=q_text, top_k=top_k, candidate_depth=20, provider="gemini")
        tokens = int(res.get("telemetry", {}).get("token_usage", {}).get("total_tokens", 0) or 0)
        mode = "live_llm" if not res.get("is_fallback") else ("partial_live_with_fallback" if tokens > 0 else "offline_fallback")
        llm_per_query_status[q_text] = {
            "execution_mode": mode,
            "tokens": tokens,
            "fallback_reason": res.get("fallback_reason"),
            "latency_ms": res.get("telemetry", {}).get("total_latency_ms"),
        }
        return res.get("precedents", [])

    llm_agg_all, llm_pq_rows = eval_per_query("LLM Pipeline (gemini-3-flash-preview)", llm_fn, test_df)
    for row in llm_pq_rows:
        q_txt_full = test_df[test_df["query_id"] == row["query_id"]]["query_text"].iloc[0]
        st = llm_per_query_status.get(q_txt_full, {})
        row["execution_mode"] = st.get("execution_mode", "offline_fallback")
        row["tokens"] = st.get("tokens", 0)

    fully_live_rows = [r for r in llm_pq_rows if r["execution_mode"] == "live_llm"]
    partial_rows = [r for r in llm_pq_rows if r["execution_mode"] == "partial_live_with_fallback"]
    offline_rows = [r for r in llm_pq_rows if r["execution_mode"] == "offline_fallback"]

    def _subset_agg(rows: List[Dict[str, Any]], label: str) -> Dict[str, Any]:
        if not rows:
            return {"subset": label, "num_queries": 0}
        return {
            "subset": label,
            "num_queries": len(rows),
            "P@5": round(float(np.mean([r["P@5"] for r in rows])), 4),
            "R@5": round(float(np.mean([r["R@5"] for r in rows])), 4),
            "P@10": round(float(np.mean([r["P@10"] for r in rows])), 4),
            "R@10": round(float(np.mean([r["R@10"] for r in rows])), 4),
            "MRR": round(float(np.mean([r["mrr"] for r in rows])), 4),
            "MAP": round(float(np.mean([r["ap"] for r in rows])), 4),
            "NDCG@5": round(float(np.mean([r["NDCG@5"] for r in rows])), 4),
            "NDCG@10": round(float(np.mean([r["NDCG@10"] for r in rows])), 4),
            "mean_latency_ms": round(float(np.mean([r["latency_ms"] for r in rows])), 2),
            "total_tokens": sum(r["tokens"] for r in rows),
        }

    llm_breakdown = {
        "all_queries": llm_agg_all,
        "fully_live_only": _subset_agg(fully_live_rows, "live_llm"),
        "partial_live_with_fallback": _subset_agg(partial_rows, "partial_live_with_fallback"),
        "offline_fallback_only": _subset_agg(offline_rows, "offline_fallback"),
        "per_query": llm_pq_rows,
    }
    print("LLM Mode Breakdown:", json.dumps({k: v for k, v in llm_breakdown.items() if k != "per_query"}, indent=2))

    # 4. Error Analysis on Tuned Innovation vs RRF
    rrf_rows = {r["query_id"]: r for r in per_query_by_method["5. BM25 + SBERT + RRF"]}
    innov_rows = {r["query_id"]: r for r in per_query_by_method["7. RR + Entity Hybrid (Tuned)"]}
    error_analysis = []
    for qid, r_row in rrf_rows.items():
        i_row = innov_rows[qid]
        error_analysis.append({
            "query_id": qid,
            "domain": r_row["domain"],
            "query_preview": r_row["query_text"],
            "rrf_ndcg5": r_row["NDCG@5"],
            "innov_ndcg5": i_row["NDCG@5"],
            "delta_ndcg5": round(i_row["NDCG@5"] - r_row["NDCG@5"], 4),
            "rrf_mrr": r_row["mrr"],
            "innov_mrr": i_row["mrr"],
        })
    error_analysis.sort(key=lambda x: x["delta_ndcg5"])

    # 5. Save Phase 7 Report + sync Phase 3/4 JSONs used by dashboard
    phase7_out = {
        "validation_tuning": {
            "val_queries": int(val_df["query_id"].nunique()),
            "best_config": best_cfg,
            "trials": tuning_trials,
        },
        "held_out_test_nlp_results": nlp_results,
        "held_out_test_llm_breakdown": llm_breakdown,
        "error_analysis_rrf_vs_tuned_innovation": error_analysis,
    }

    os.makedirs("data/reports/retrieval_evaluation", exist_ok=True)
    with open("data/reports/retrieval_evaluation/phase7_research_validation.json", "w", encoding="utf-8") as f:
        json.dump(phase7_out, f, indent=2)

    # Update phase3_nlp_benchmark.json benchmark_a with validation-tuned results
    p3_path = "data/reports/retrieval_evaluation/phase3_nlp_benchmark.json"
    if os.path.exists(p3_path):
        with open(p3_path, "r", encoding="utf-8") as f:
            p3 = json.load(f)
        p3["benchmark_a_disjoint_10_queries"]["results"] = nlp_results
        p3["benchmark_a_disjoint_10_queries"]["validation_tuned_config"] = best_cfg
        with open(p3_path, "w", encoding="utf-8") as f:
            json.dump(p3, f, indent=2)

    # Update phase4_nlp_vs_llm_comparison.json with separated live vs partial vs fallback breakdown
    p4_path = "data/reports/retrieval_evaluation/phase4_nlp_vs_llm_comparison.json"
    if os.path.exists(p4_path):
        with open(p4_path, "r", encoding="utf-8") as f:
            p4 = json.load(f)
        p4["comparison_results"] = [
            nlp_results[4],  # BM25+SBERT+RRF
            nlp_results[5],  # Supervised LR Reranker
            nlp_results[6],  # Tuned RR + Entity Hybrid
            llm_agg_all,
        ]
        p4["llm_mode_breakdown"] = {k: v for k, v in llm_breakdown.items() if k != "per_query"}
        p4["llm_diagnostics"]["total_tokens_consumed"] = sum(r["tokens"] for r in llm_pq_rows)
        with open(p4_path, "w", encoding="utf-8") as f:
            json.dump(p4, f, indent=2)

    print("\nSaved phase7_research_validation.json and synchronized dashboard benchmark JSONs.")


if __name__ == "__main__":
    main()
