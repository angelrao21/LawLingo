"""
compare_nlp_vs_llm.py - Fair Comparison of Independent NLP vs. LLM Precedent Retrieval (Phase 4).

Evaluates both pipelines on the exact same 10 query-disjoint held-out queries
(data/evaluation/held_out_test_queries_disjoint.csv) with identical top_k=10 and date restrictions.
Clearly distinguishes live LLM execution from offline fallback when API keys are absent.
"""

import json
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath("."))
from scripts.evaluate_phase3_retrieval import evaluate_method
from src.llm.pipeline import LLMSearchPipeline
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.entity_rr_hybrid_retriever import EntityRhetoricalHybridRetriever
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.supervised_reranker import SupervisedPrecedentReranker


def main():
    print("=" * 75)
    print("PHASE 4: INDEPENDENT NLP VS. LLM PRECEDENT RETRIEVAL COMPARISON")
    print("=" * 75)

    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    rr_service = RhetoricalRoleInferenceService("models/rhetorical_roles_inlegalbert/best_tuned_checkpoint")
    reranker = SupervisedPrecedentReranker.load(
        "models/reranker/precedent_logreg_reranker.pkl",
        hybrid_retriever=hybrid,
        rhetorical_service=rr_service,
    )
    innov = EntityRhetoricalHybridRetriever(hybrid_retriever=hybrid, rhetorical_service=rr_service)
    llm_pipeline = LLMSearchPipeline(retriever=hybrid)

    disjoint_df = pd.read_csv("data/evaluation/held_out_test_queries_disjoint.csv")

    # Collect per-query telemetry, citation validity, and overlap
    llm_outputs: Dict[str, Dict[str, Any]] = {}
    nlp_outputs: Dict[str, List[str]] = {}

    def llm_retrieve_fn(q_text: str, top_k: int = 10):
        time.sleep(1.5)  # Respect Gemini free-tier RPM limits
        res = llm_pipeline.retrieve_precedents(query=q_text, top_k=top_k, candidate_depth=20, provider="gemini")
        llm_outputs[q_text] = res
        return res.get("precedents", [])

    def nlp_rr_fn(q_text: str, top_k: int = 10):
        res = innov.retrieve(q_text, top_k=top_k, ablation="full")
        nlp_outputs[q_text] = [r["document_key"] for r in res]
        return res

    metrics_rrf = evaluate_method("NLP: BM25 + SBERT + RRF", lambda q, top_k: hybrid.retrieve(q, top_k=top_k, mode="chunk", diversify=True, min_similarity=None), disjoint_df)
    metrics_lr = evaluate_method("NLP: Supervised LR Reranker", lambda q, top_k: reranker.retrieve(q, top_k=top_k), disjoint_df)
    metrics_innov = evaluate_method("NLP: RR + Entity Hybrid", nlp_rr_fn, disjoint_df)
    metrics_llm = evaluate_method("LLM Pipeline (retrieve_precedents)", llm_retrieve_fn, disjoint_df)

    # Compute overlap, citation validity, token usage, execution mode
    overlaps = []
    valid_rates = []
    total_tokens = 0
    execution_modes = set()
    fallback_reasons = set()

    for q_text, llm_res in llm_outputs.items():
        execution_modes.add(llm_res.get("execution_mode", "unknown"))
        if llm_res.get("fallback_reason"):
            fallback_reasons.add(llm_res["fallback_reason"])
        tok = llm_res.get("telemetry", {}).get("token_usage", {})
        total_tokens += int(tok.get("total_tokens", 0))

        llm_keys = [p["document_key"] for p in llm_res.get("precedents", [])]
        nlp_keys = nlp_outputs.get(q_text, [])
        if llm_keys or nlp_keys:
            jaccard = len(set(llm_keys) & set(nlp_keys)) / max(1, len(set(llm_keys) | set(nlp_keys)))
            overlaps.append(jaccard)

        verified_count = sum(1 for p in llm_res.get("precedents", []) if p.get("corpus_verified"))
        valid_rates.append(verified_count / max(1, len(llm_keys)))

    # Temporal restriction check on LLM pipeline
    t_res = llm_pipeline.retrieve_precedents(
        "Section 302 IPC murder circumstantial evidence",
        top_k=5,
        query_date="2023-12-31",
        provider="gemini",
    )
    llm_years = [p.get("judgment_year") for p in t_res.get("precedents", [])]
    llm_future_leaks = [y for y in llm_years if y is not None and y > 2023]

    summary = {
        "evaluation_dataset": "data/evaluation/held_out_test_queries_disjoint.csv (10 queries, 36 graded pairs)",
        "llm_execution_mode": sorted(list(execution_modes)),
        "llm_blocker": sorted(list(fallback_reasons)),
        "comparison_results": [metrics_rrf, metrics_lr, metrics_innov, metrics_llm],
        "llm_diagnostics": {
            "mean_top10_jaccard_overlap_with_nlp_innov": round(float(np.mean(overlaps)), 4) if overlaps else 0.0,
            "corpus_citation_validity_rate": round(float(np.mean(valid_rates)), 4) if valid_rates else 1.0,
            "total_tokens_consumed": total_tokens,
            "temporal_filter_check": {
                "query_date": "2023-12-31",
                "returned_years": llm_years,
                "future_cases_leaked": len(llm_future_leaks),
                "passed": len(llm_future_leaks) == 0,
            },
        },
    }

    out_path = "data/reports/retrieval_evaluation/phase4_nlp_vs_llm_comparison.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\nLLM Diagnostics:", json.dumps(summary["llm_diagnostics"], indent=2))
    print("LLM Execution Mode:", summary["llm_execution_mode"])
    if summary["llm_blocker"]:
        print("LLM Blocker:", summary["llm_blocker"])
    print(f"Saved Phase 4 comparison to {out_path}")


if __name__ == "__main__":
    main()
