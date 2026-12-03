"""
evaluate_phase3_retrieval.py - Comprehensive Phase 3 NLP Precedent Retrieval Benchmark.

Evaluates all 7 LLM-free NLP retrieval methods on the exact same query-disjoint held-out
test set (data/evaluation/held_out_test_queries_disjoint.csv: 10 queries, 36 graded pairs),
plus unsupervised + ablation evaluation on the full 50-query benchmark (174 pairs):
  1. BoW (CountVectorizer + L2 cosine)
  2. TF-IDF (TfidfVectorizer + sublinear TF cosine)
  3. BM25 (BM25Okapi + legal_tokenize)
  4. Pretrained SBERT (all-MiniLM-L6-v2)
  5. BM25 + SBERT + RRF (HybridRetriever)
  6. Supervised LR Reranker (LogisticRegression on lexical, semantic, RRF, entity, RR features)
  7. Proposed Innovation: Rhetorical-Role-Aware & Legal-Entity-Enhanced Hybrid Retrieval
     (plus ablations: rr_only, entity_only)

Metrics: Precision@5, Precision@10, Recall@5, Recall@10, MRR, MAP, NDCG@5, NDCG@10, Latency (ms).
Also verifies temporal filtering (preventing future judgments when query_date is supplied).
"""

import json
import math
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.entity_rr_hybrid_retriever import EntityRhetoricalHybridRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.lexical_baselines import LexicalBaselineRetriever
from src.retrieval.supervised_reranker import SupervisedPrecedentReranker


def dcg_at_k(relevances: List[int], k: int) -> float:
    return sum((2 ** rel - 1) / math.log2(idx + 2) for idx, rel in enumerate(relevances[:k]))


def evaluate_method(
    name: str,
    retrieve_fn,
    queries_df: pd.DataFrame,
    k_values: tuple = (5, 10),
) -> Dict[str, Any]:
    grouped = queries_df.groupby("query_id")
    per_query_metrics = []
    latencies_ms = []

    for qid, group in grouped:
        q_text = str(group["query_text"].iloc[0])
        rel_map = {str(r["document_key"]): int(r["relevance_grade"]) for _, r in group.iterrows()}
        relevant_docs = {dk for dk, g in rel_map.items() if g >= 1}
        if not relevant_docs:
            continue

        t0 = time.perf_counter()
        results = retrieve_fn(q_text, top_k=max(k_values))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(elapsed_ms)

        retrieved_keys = [str(r["document_key"]) for r in results]
        rel_grades = [rel_map.get(dk, 0) for dk in retrieved_keys]
        rel_binary = [1 if rel_map.get(dk, 0) >= 1 else 0 for dk in retrieved_keys]

        # MRR
        mrr = 0.0
        for idx, b in enumerate(rel_binary):
            if b == 1:
                mrr = 1.0 / (idx + 1)
                break

        # AP
        hits = 0
        precisions = []
        for idx, b in enumerate(rel_binary):
            if b == 1:
                hits += 1
                precisions.append(hits / (idx + 1))
        ap = sum(precisions) / len(relevant_docs) if relevant_docs else 0.0

        ideal_grades = sorted(rel_map.values(), reverse=True)

        row = {"query_id": qid, "mrr": mrr, "ap": ap}
        for k in k_values:
            p_k = sum(rel_binary[:k]) / k
            r_k = sum(rel_binary[:k]) / len(relevant_docs)
            idcg = dcg_at_k(ideal_grades, k)
            ndcg_k = dcg_at_k(rel_grades, k) / idcg if idcg > 0 else 0.0
            row[f"P@{k}"] = p_k
            row[f"R@{k}"] = r_k
            row[f"NDCG@{k}"] = ndcg_k

        per_query_metrics.append(row)

    n_q = len(per_query_metrics)
    agg = {
        "method": name,
        "num_queries": n_q,
        "MRR": round(float(np.mean([m["mrr"] for m in per_query_metrics])), 4),
        "MAP": round(float(np.mean([m["ap"] for m in per_query_metrics])), 4),
        "mean_latency_ms": round(float(np.mean(latencies_ms)), 2),
    }
    for k in k_values:
        agg[f"P@{k}"] = round(float(np.mean([m[f"P@{k}"] for m in per_query_metrics])), 4)
        agg[f"R@{k}"] = round(float(np.mean([m[f"R@{k}"] for m in per_query_metrics])), 4)
        agg[f"NDCG@{k}"] = round(float(np.mean([m[f"NDCG@{k}"] for m in per_query_metrics])), 4)

    print(
        f"  [{name:34s}] P@5={agg['P@5']:.4f} | R@5={agg['R@5']:.4f} | "
        f"MRR={agg['MRR']:.4f} | MAP={agg['MAP']:.4f} | NDCG@5={agg['NDCG@5']:.4f} | {agg['mean_latency_ms']:.1f}ms"
    )
    return agg


def verify_temporal_filter(innov_retriever: EntityRhetoricalHybridRetriever) -> Dict[str, Any]:
    test_q = "Section 302 IPC murder conviction circumstantial evidence last seen theory"
    res_2023 = innov_retriever.retrieve(test_q, top_k=10, query_date="2023-12-31")
    years = [r.get("judgment_year") for r in res_2023]
    future_found = [y for y in years if y is not None and y > 2023]
    return {
        "query_date": "2023-12-31",
        "returned_count": len(res_2023),
        "returned_years": years,
        "future_cases_leaked": len(future_found),
        "passed": len(future_found) == 0 and len(res_2023) > 0,
    }


def main():
    print("Loading indexes and models for Phase 3 benchmark...")
    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    bow = LexicalBaselineRetriever.load_from_catalog(mode="bow")
    tfidf = LexicalBaselineRetriever.load_from_catalog(mode="tfidf")
    rr_service = RhetoricalRoleInferenceService("models/rhetorical_roles_inlegalbert/best_tuned_checkpoint")
    reranker = SupervisedPrecedentReranker.load(
        "models/reranker/precedent_logreg_reranker.pkl",
        hybrid_retriever=hybrid,
        rhetorical_service=rr_service,
    )
    innov = EntityRhetoricalHybridRetriever(hybrid_retriever=hybrid, rhetorical_service=rr_service)

    disjoint_df = pd.read_csv("data/evaluation/held_out_test_queries_disjoint.csv")
    full_50_df = pd.read_csv("data/evaluation/ground_truth_testset_50queries.csv")

    methods = [
        ("1. BoW Baseline", lambda q, top_k: bow.retrieve(q, top_k=top_k)),
        ("2. TF-IDF Baseline", lambda q, top_k: tfidf.retrieve(q, top_k=top_k)),
        ("3. BM25", lambda q, top_k: hybrid.bm25.retrieve(q, top_k=top_k, mode="chunk", diversify=True)),
        ("4. Pretrained SBERT", lambda q, top_k: hybrid.semantic.retrieve(q, top_k=top_k, mode="chunk", diversify=True, min_similarity=None)),
        ("5. BM25 + SBERT + RRF", lambda q, top_k: hybrid.retrieve(q, top_k=top_k, mode="chunk", diversify=True, min_similarity=None)),
        ("6. Supervised LR Reranker", lambda q, top_k: reranker.retrieve(q, top_k=top_k)),
        ("7. RR + Entity Hybrid (Full)", lambda q, top_k: innov.retrieve(q, top_k=top_k, ablation="full")),
        ("7a. Ablation: RR-Only Hybrid", lambda q, top_k: innov.retrieve(q, top_k=top_k, ablation="rr_only")),
        ("7b. Ablation: Entity-Only Hybrid", lambda q, top_k: innov.retrieve(q, top_k=top_k, ablation="entity_only")),
    ]

    print("\n=== BENCHMARK A: 10 QUERY-DISJOINT HELD-OUT QUERIES (FAIR ALL-METHOD COMPARISON) ===")
    disjoint_results = [evaluate_method(name, fn, disjoint_df) for name, fn in methods]

    print("\n=== BENCHMARK B: FULL 50-QUERY SET (UNSUPERVISED & INNOVATION ABLATION) ===")
    unsupervised_methods = [m for m in methods if "Supervised LR Reranker" not in m[0]]
    full50_results = [evaluate_method(name, fn, full_50_df) for name, fn in unsupervised_methods]

    print("\n=== TEMPORAL FILTER VERIFICATION (NO FUTURE CASES) ===")
    temporal_check = verify_temporal_filter(innov)
    print(temporal_check)

    report = {
        "benchmark_a_disjoint_10_queries": {
            "description": "10 strictly query-disjoint held-out queries (36 graded pairs). Fair comparison including Supervised LR Reranker.",
            "disclosure": "Incomplete relevance judgments (avg ~3.6 graded docs/query) and small test size (10 queries); Precision@K is bounded by known relevant docs per query.",
            "results": disjoint_results,
        },
        "benchmark_b_full_50_queries": {
            "description": "All 50 queries (174 graded pairs) for unsupervised & innovation ablations.",
            "disclosure": "Incomplete relevance judgments across 2,488 corpus cases (avg ~3.5 judged docs/query).",
            "results": full50_results,
        },
        "temporal_filter_verification": temporal_check,
    }

    out_path = "data/reports/retrieval_evaluation/phase3_nlp_benchmark.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\nSaved Phase 3 Retrieval Benchmark to {out_path}")


if __name__ == "__main__":
    main()
