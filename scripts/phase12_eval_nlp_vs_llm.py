"""
scripts/phase12_eval_nlp_vs_llm.py - Fair, Mode-Separated Live Gemini vs. Active NLP Benchmark.

Evaluates the active production NLP retrievers (RR + Entity Hybrid Phase 7, Supervised Reranker v2)
and the independent 3-stage Gemini pipeline on the exact 10 query-disjoint held-out test queries
(similarity_pairs_expanded.parquet split == 'test', 36 graded pairs).

Strictly separates live_llm, partial_live_with_fallback, and offline_fallback subsets.
"""

import json
import os
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.phase10_retrieval_and_benchmark import eval_ranking
from src.llm.pipeline import LLMSearchPipeline
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.entity_rr_hybrid_retriever import EntityRhetoricalHybridRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.supervised_reranker import SupervisedPrecedentReranker


def main():
    pairs_df = pd.read_parquet("data/training/similarity_pairs_expanded.parquet")
    test_df = pairs_df[pairs_df["split"] == "test"].reset_index(drop=True)

    q_texts: Dict[str, str] = {}
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    for _, r in test_df.iterrows():
        qid = str(r["query_id"])
        q_texts[qid] = str(r["query_text"])
        qrels[qid][str(r["document_key"])] = int(r["relevance_grade"])

    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    rr_path = (
        "models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint"
        if os.path.exists("models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint")
        else "models/rhetorical_roles_inlegalbert/best_tuned_checkpoint"
    )
    rr_service = RhetoricalRoleInferenceService(rr_path)
    reranker_v2 = SupervisedPrecedentReranker.load(
        "models/reranker/phase10_reranker_v2.pkl", hybrid_retriever=hybrid, rhetorical_service=rr_service
    )
    rr_hybrid = EntityRhetoricalHybridRetriever(hybrid, rr_service, alpha_entity=0.0, beta_semantic=0.0)
    llm_pipeline = LLMSearchPipeline(retriever=hybrid)

    # 1. Active NLP methods
    nlp_methods = {}
    for name, fn in [
        ("NLP: RR + Entity Hybrid (Phase 7 Tuned)", lambda qt: [r["document_key"] for r in rr_hybrid.retrieve(qt, top_k=10, ablation="rr_only")]),
        ("NLP: Supervised Reranker v2 (Active)", lambda qt: [r["document_key"] for r in reranker_v2.retrieve(qt, top_k=10)]),
    ]:
        t0 = time.perf_counter()
        ranked = {qid: fn(qt) for qid, qt in q_texts.items()}
        lat = round(((time.perf_counter() - t0) * 1000.0) / len(q_texts), 2)
        m = eval_ranking(ranked, dict(qrels))
        nlp_methods[name] = {**m, "mean_latency_ms": lat, "num_queries": len(q_texts)}

    # 2. Live Gemini 3-stage pipeline (mode-separated)
    llm_ranked_by_mode: Dict[str, Dict[str, List[str]]] = defaultdict(dict)
    llm_qrels_by_mode: Dict[str, Dict[str, Dict[str, int]]] = defaultdict(dict)
    latencies_by_mode: Dict[str, List[float]] = defaultdict(list)
    tokens_by_mode: Dict[str, int] = defaultdict(int)
    valid_rates: List[float] = []
    per_query_log = []

    for qid, qt in q_texts.items():
        time.sleep(1.5)  # Respect RPM
        t0 = time.perf_counter()
        res = llm_pipeline.retrieve_precedents(query=qt, top_k=10, candidate_depth=20, provider="gemini")
        lat_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        mode = res.get("execution_mode", "offline_fallback")
        precs = res.get("precedents", [])
        keys = [p["document_key"] for p in precs]
        tok = int(res.get("telemetry", {}).get("token_usage", {}).get("total_tokens", 0))
        v_rate = sum(1 for p in precs if p.get("corpus_verified")) / max(1, len(keys))
        valid_rates.append(v_rate)

        llm_ranked_by_mode[mode][qid] = keys
        llm_qrels_by_mode[mode][qid] = qrels[qid]
        latencies_by_mode[mode].append(lat_ms)
        tokens_by_mode[mode] += tok
        per_query_log.append({
            "query_id": qid,
            "execution_mode": mode,
            "latency_ms": lat_ms,
            "tokens": tok,
            "citation_validity": round(v_rate, 4),
            "fallback_reason": res.get("fallback_reason"),
        })
        print(f"  [{qid}] mode={mode} | lat={lat_ms}ms | tokens={tok} | valid={v_rate:.2f}")

    llm_separated = {}
    for mode in ("live_llm", "partial_live_with_fallback", "offline_fallback"):
        if mode in llm_ranked_by_mode:
            m = eval_ranking(llm_ranked_by_mode[mode], llm_qrels_by_mode[mode])
            llm_separated[mode] = {
                **m,
                "num_queries": len(llm_ranked_by_mode[mode]),
                "mean_latency_ms": round(float(np.mean(latencies_by_mode[mode])), 2),
                "total_tokens": tokens_by_mode[mode],
            }

    out = {
        "evaluation_date": "2026-12-03",
        "test_set": "10 query-disjoint held-out test queries (36 graded pairs)",
        "active_nlp_pipelines": nlp_methods,
        "llm_mode_separated": llm_separated,
        "overall_corpus_citation_validity": round(float(np.mean(valid_rates)), 4),
        "per_query_llm_log": per_query_log,
    }
    os.makedirs("data/reports/retrieval_evaluation", exist_ok=True)
    out_path = "data/reports/retrieval_evaluation/phase12_nlp_vs_llm_final.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print("\nSaved", out_path)
    print(json.dumps({"nlp": nlp_methods, "llm_separated": llm_separated}, indent=2))


if __name__ == "__main__":
    main()
