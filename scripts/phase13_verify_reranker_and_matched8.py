"""
scripts/phase13_verify_reranker_and_matched8.py - Verify Runtime Reranker Alignment & Matched 8-Query Comparison.
"""

import json
import os
import sys
import time
from collections import defaultdict

import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase10_retrieval_and_benchmark import eval_ranking
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.entity_rr_hybrid_retriever import EntityRhetoricalHybridRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.supervised_reranker import SupervisedPrecedentReranker


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    pairs_df = pd.read_parquet("data/training/similarity_pairs_expanded.parquet")
    test_df = pairs_df[pairs_df["split"] == "test"].reset_index(drop=True)

    q_texts = {}
    qrels = defaultdict(dict)
    for _, r in test_df.iterrows():
        qid = str(r["query_id"])
        q_texts[qid] = str(r["query_text"])
        qrels[qid][str(r["document_key"])] = int(r["relevance_grade"])

    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    rr_path = "models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint"
    rr_service = RhetoricalRoleInferenceService(rr_path)
    reranker_v2 = SupervisedPrecedentReranker.load(
        "models/reranker/phase10_reranker_v2.pkl", hybrid_retriever=hybrid, rhetorical_service=rr_service
    )
    rr_hybrid = EntityRhetoricalHybridRetriever(hybrid, rr_service, alpha_entity=0.0, beta_semantic=0.0)

    # 1. Verify runtime Reranker v2 on all 10 held-out test queries
    t0 = time.perf_counter()
    rerank_10 = {qid: [r["document_key"] for r in reranker_v2.retrieve(qt, top_k=10)] for qid, qt in q_texts.items()}
    rerank_lat = round(((time.perf_counter() - t0) * 1000.0) / len(q_texts), 2)
    rerank_10_metrics = {**eval_ranking(rerank_10, dict(qrels)), "mean_latency_ms": rerank_lat}

    # 2. Matched 8-query comparison on exact live_llm query IDs from Phase 12
    with open("data/reports/retrieval_evaluation/phase12_nlp_vs_llm_final.json", "r", encoding="utf-8") as f:
        p12 = json.load(f)

    live_qids = [r["query_id"] for r in p12["per_query_llm_log"] if r["execution_mode"] == "live_llm"]
    qrels_8 = {qid: qrels[qid] for qid in live_qids}

    t1 = time.perf_counter()
    rr_8 = {qid: [r["document_key"] for r in rr_hybrid.retrieve(q_texts[qid], top_k=10, ablation="rr_only")] for qid in live_qids}
    rr_8_lat = round(((time.perf_counter() - t1) * 1000.0) / len(live_qids), 2)

    rerank_8 = {qid: rerank_10[qid] for qid in live_qids}

    matched_8 = {
        "matched_query_ids": live_qids,
        "nlp_rr_entity_hybrid": {**eval_ranking(rr_8, qrels_8), "mean_latency_ms": rr_8_lat, "num_queries": len(live_qids)},
        "nlp_supervised_reranker_v2": {**eval_ranking(rerank_8, qrels_8), "mean_latency_ms": rerank_lat, "num_queries": len(live_qids)},
        "llm_live_gemini": p12["llm_mode_separated"]["live_llm"],
        "llm_offline_fallback_unmatched_2q": p12["llm_mode_separated"].get("offline_fallback"),
    }

    out = {
        "runtime_reranker_v2_10q_aligned": rerank_10_metrics,
        "matched_8_query_comparison": matched_8,
    }
    out_path = "data/reports/retrieval_evaluation/phase13_matched_evaluation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
