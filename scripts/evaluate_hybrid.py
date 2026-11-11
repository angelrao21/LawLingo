"""
evaluate_hybrid.py - Comprehensive Evaluation & 3-Way Comparison: BM25 vs. Semantic vs. Hybrid Retrieval.

Evaluates all three systems under identical queries and candidate depths.
Measures:
- Rank overlap (Jaccard similarity @ 5, @ 10)
- Hybrid composition (% mutual hits, % BM25-exclusive, % Semantic-exclusive)
- Query latencies
- Formal IR metrics (if verified ground-truth labels exist; marks as pending if absent).
Saves machine-readable raw output to data/reports/hybrid_retrieval_results.json.
"""

import os
import sys
import math
import json
import time
import argparse
from typing import Dict, List, Any, Optional
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever
from src.retrieval.hybrid_retriever import HybridRetriever


BENCHMARK_QUERIES = [
    {"query_id": "Q001", "query_text": "anticipatory bail and personal liberty"},
    {"query_id": "Q002", "query_text": "Article 21 right to life and personal liberty"},
    {"query_id": "Q003", "query_text": "Section 498A cruelty and matrimonial disputes"},
    {"query_id": "Q004", "query_text": "quashing of criminal proceedings"},
    {"query_id": "Q005", "query_text": "principles governing regular bail"},
]


def compute_ndcg_at_k(retrieved_keys: List[str], ground_truth_dict: Dict[str, int], k: int = 10) -> float:
    """Compute Normalized Discounted Cumulative Gain at rank K."""
    dcg = 0.0
    for i, key in enumerate(retrieved_keys[:k]):
        rel = ground_truth_dict.get(key, 0)
        gain = (2 ** rel) - 1
        dcg += gain / math.log2(i + 2)

    ideal_rels = sorted(ground_truth_dict.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        gain = (2 ** rel) - 1
        idcg += gain / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_single_system(
    retriever_func,
    system_name: str,
    queries: List[Dict[str, str]],
    ground_truth: Optional[pd.DataFrame] = None,
    top_k: int = 10,
    rel_threshold: int = 2,
    mode: str = "document",
) -> Dict[str, Any]:
    """Execute retrieval and compute metrics for a single system."""
    has_labels = (
        ground_truth is not None
        and "relevance_grade" in ground_truth.columns
        and ground_truth["relevance_grade"].notna().any()
        and (ground_truth["relevance_grade"] != "").any()
    )

    results_by_query = {}
    latencies = []

    for q in queries:
        qid = q["query_id"]
        qtext = q["query_text"]

        t0 = time.time()
        res = retriever_func(qtext, top_k=top_k, mode=mode)
        lat = (time.time() - t0) * 1000.0
        latencies.append(lat)

        results_by_query[qid] = {
            "query_text": qtext,
            "latency_ms": round(lat, 2),
            "results": res,
        }

    metrics = {
        "system": system_name,
        "queries_count": len(queries),
        "mean_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
        "labels_available": bool(has_labels),
    }

    if has_labels:
        grouped = ground_truth.groupby("query_id")
        mrr_list = []
        recall_5_list = []
        recall_10_list = []
        ndcg_10_list = []
        prec_10_list = []

        for q in queries:
            qid = q["query_id"]
            if qid not in grouped.groups:
                continue
            group = grouped.get_group(qid)
            gt_dict = {}
            relevant_keys = set()
            for _, row in group.iterrows():
                if pd.notna(row["relevance_grade"]) and str(row["relevance_grade"]).strip() != "":
                    grade = int(row["relevance_grade"])
                    dkey = row["document_key"]
                    gt_dict[dkey] = grade
                    if grade >= rel_threshold:
                        relevant_keys.add(dkey)

            retrieved_keys = [r.get("document_key") or r.get("chunk_id") for r in results_by_query[qid]["results"]]

            # MRR
            rr = 0.0
            for i, key in enumerate(retrieved_keys[:10]):
                if key in relevant_keys:
                    rr = 1.0 / (i + 1)
                    break
            mrr_list.append(rr)

            # Recall
            if relevant_keys:
                hits_5 = len(set(retrieved_keys[:5]).intersection(relevant_keys))
                hits_10 = len(set(retrieved_keys[:10]).intersection(relevant_keys))
                recall_5_list.append(hits_5 / len(relevant_keys))
                recall_10_list.append(hits_10 / len(relevant_keys))
            else:
                recall_5_list.append(0.0)
                recall_10_list.append(0.0)

            # nDCG@10
            ndcg_10_list.append(compute_ndcg_at_k(retrieved_keys, gt_dict, k=10))

            # Precision@10
            hits_10 = len(set(retrieved_keys[:10]).intersection(relevant_keys))
            prec_10_list.append(hits_10 / 10.0)

        metrics.update({
            "mean_mrr_10": round(float(np.mean(mrr_list)), 4) if mrr_list else None,
            "mean_recall_5": round(float(np.mean(recall_5_list)), 4) if recall_5_list else None,
            "mean_recall_10": round(float(np.mean(recall_10_list)), 4) if recall_10_list else None,
            "mean_ndcg_10": round(float(np.mean(ndcg_10_list)), 4) if ndcg_10_list else None,
            "mean_precision_10": round(float(np.mean(prec_10_list)), 4) if prec_10_list else None,
        })
    else:
        metrics.update({
            "mean_mrr_10": "PENDING_VERIFIED_ANNOTATION",
            "mean_recall_5": "PENDING_VERIFIED_ANNOTATION",
            "mean_recall_10": "PENDING_VERIFIED_ANNOTATION",
            "mean_ndcg_10": "PENDING_VERIFIED_ANNOTATION",
            "mean_precision_10": "PENDING_VERIFIED_ANNOTATION",
        })

    return {
        "metrics": metrics,
        "query_results": results_by_query,
    }


def compute_3way_analysis(
    bm25_res: Dict[str, Any],
    sem_res: Dict[str, Any],
    hyb_res: Dict[str, Any],
    top_k: int = 10,
    mode: str = "document",
) -> Dict[str, Any]:
    """Compute 3-way overlap and composition metrics."""
    key_field = "chunk_id" if mode == "chunk" else "document_key"

    analysis_by_query = {}
    jaccards_bm25_hyb_10 = []
    jaccards_sem_hyb_10 = []
    jaccards_bm25_sem_10 = []

    mutual_ratios = []
    bm25_only_ratios = []
    sem_only_ratios = []

    for qid in bm25_res:
        b_keys = [r.get(key_field) for r in bm25_res[qid]["results"][:top_k]]
        s_keys = [r.get(key_field) for r in sem_res[qid]["results"][:top_k]]
        h_keys = [r.get(key_field) for r in hyb_res[qid]["results"][:top_k]]

        set_b = set(b_keys)
        set_s = set(s_keys)
        set_h = set(h_keys)

        # Jaccards
        j_bh = len(set_b.intersection(set_h)) / len(set_b.union(set_h)) if set_b.union(set_h) else 0.0
        j_sh = len(set_s.intersection(set_h)) / len(set_s.union(set_h)) if set_s.union(set_h) else 0.0
        j_bs = len(set_b.intersection(set_s)) / len(set_b.union(set_s)) if set_b.union(set_s) else 0.0

        jaccards_bm25_hyb_10.append(j_bh)
        jaccards_sem_hyb_10.append(j_sh)
        jaccards_bm25_sem_10.append(j_bs)

        # In hybrid results, check contributing retrievers
        h_results = hyb_res[qid]["results"][:top_k]
        mutual_count = sum(1 for r in h_results if "bm25" in r.get("contributing_retrievers", []) and "semantic" in r.get("contributing_retrievers", []))
        b_only_count = sum(1 for r in h_results if r.get("contributing_retrievers", []) == ["bm25"])
        s_only_count = sum(1 for r in h_results if r.get("contributing_retrievers", []) == ["semantic"])

        n_hyb = max(len(h_results), 1)
        mutual_ratios.append(mutual_count / n_hyb)
        bm25_only_ratios.append(b_only_count / n_hyb)
        sem_only_ratios.append(s_only_count / n_hyb)

        analysis_by_query[qid] = {
            "query_text": hyb_res[qid]["query_text"],
            "jaccard_bm25_hybrid_at_10": round(j_bh, 4),
            "jaccard_semantic_hybrid_at_10": round(j_sh, 4),
            "jaccard_bm25_semantic_at_10": round(j_bs, 4),
            "hybrid_composition_at_10": {
                "mutual_hits": mutual_count,
                "bm25_only_hits": b_only_count,
                "semantic_only_hits": s_only_count,
                "total": len(h_results),
            },
        }

    return {
        "mean_jaccard_bm25_hybrid_at_10": round(float(np.mean(jaccards_bm25_hyb_10)), 4) if jaccards_bm25_hyb_10 else 0.0,
        "mean_jaccard_semantic_hybrid_at_10": round(float(np.mean(jaccards_sem_hyb_10)), 4) if jaccards_sem_hyb_10 else 0.0,
        "mean_jaccard_bm25_semantic_at_10": round(float(np.mean(jaccards_bm25_sem_10)), 4) if jaccards_bm25_sem_10 else 0.0,
        "mean_hybrid_mutual_hit_percentage": round(float(np.mean(mutual_ratios)) * 100.0, 2) if mutual_ratios else 0.0,
        "mean_hybrid_bm25_only_percentage": round(float(np.mean(bm25_only_ratios)) * 100.0, 2) if bm25_only_ratios else 0.0,
        "mean_hybrid_semantic_only_percentage": round(float(np.mean(sem_only_ratios)) * 100.0, 2) if sem_only_ratios else 0.0,
        "queries": analysis_by_query,
    }


def main():
    parser = argparse.ArgumentParser(description="LawLingo 3-Way Retrieval Evaluation: BM25 vs. Semantic vs. Hybrid")
    parser.add_argument("--bm25-dir", type=str, default="data/indexes/bm25", help="BM25 index directory")
    parser.add_argument("--semantic-dir", type=str, default="data/indexes/semantic", help="Semantic index directory")
    parser.add_argument("--lookup-path", type=str, default="data/processed/source_lookup.parquet", help="Source lookup table")
    parser.add_argument("--queries-file", type=str, default="data/evaluation/queries_template.csv", help="Queries CSV")
    parser.add_argument("--top-k", type=int, default=10, help="Retrieval depth (default: 10)")
    parser.add_argument("--mode", type=str, choices=["chunk", "document"], default="document", help="Evaluation mode")
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF k constant")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="BM25 weight")
    parser.add_argument("--semantic-weight", type=float, default=1.0, help="Semantic weight")
    parser.add_argument(
        "--output-json",
        type=str,
        default="data/reports/hybrid_retrieval_results.json",
        help="Path to save machine-readable results",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("LAW LINGO — 3-WAY RETRIEVAL EVALUATION (BM25 vs. SEMANTIC vs. HYBRID RRF)")
    print("=" * 80)

    # 1. Load Retrievers
    print(f"Loading indexes from: BM25='{args.bm25_dir}', Semantic='{args.semantic_dir}'")
    hybrid = HybridRetriever.load(
        bm25_dir=args.bm25_dir,
        semantic_dir=args.semantic_dir,
        source_lookup_path=args.lookup_path,
        rrf_k=args.rrf_k,
        w_bm25=args.bm25_weight,
        w_semantic=args.semantic_weight,
    )
    bm25 = hybrid.bm25
    semantic = hybrid.semantic

    # 2. Load Queries
    if os.path.exists(args.queries_file):
        df_q = pd.read_csv(args.queries_file)
        unique_q = df_q[["query_id", "query_text"]].drop_duplicates().to_dict(orient="records")
        queries = unique_q
        ground_truth = df_q
    else:
        queries = BENCHMARK_QUERIES
        ground_truth = None

    print(f"Evaluating {len(queries)} benchmark queries in {args.mode.upper()} mode (top_k={args.top_k})...\n")

    # 3. Evaluate BM25
    print("--> Running BM25 baseline...")
    bm25_eval = evaluate_single_system(
        retriever_func=bm25.retrieve,
        system_name="BM25",
        queries=queries,
        ground_truth=ground_truth,
        top_k=args.top_k,
        mode=args.mode,
    )

    # 4. Evaluate Semantic
    print("--> Running Dense Semantic baseline...")
    sem_eval = evaluate_single_system(
        retriever_func=semantic.retrieve,
        system_name="Semantic (all-MiniLM-L6-v2)",
        queries=queries,
        ground_truth=ground_truth,
        top_k=args.top_k,
        mode=args.mode,
    )

    # 5. Evaluate Hybrid
    print("--> Running Hybrid RRF retriever...")
    hyb_eval = evaluate_single_system(
        retriever_func=hybrid.retrieve,
        system_name="Hybrid (RRF k=60)",
        queries=queries,
        ground_truth=ground_truth,
        top_k=args.top_k,
        mode=args.mode,
    )

    # 6. Compute 3-Way Overlap & Composition Analysis
    three_way = compute_3way_analysis(
        bm25_res=bm25_eval["query_results"],
        sem_res=sem_eval["query_results"],
        hyb_res=hyb_eval["query_results"],
        top_k=args.top_k,
        mode=args.mode,
    )

    # 7. Print Summary
    print("\n" + "=" * 80)
    print("OPERATIONAL PERFORMANCE & LATENCY SUMMARY")
    print("=" * 80)
    print(f"BM25 Mean Latency:     {bm25_eval['metrics']['mean_latency_ms']:.2f} ms")
    print(f"Semantic Mean Latency: {sem_eval['metrics']['mean_latency_ms']:.2f} ms")
    print(f"Hybrid Mean Latency:   {hyb_eval['metrics']['mean_latency_ms']:.2f} ms")

    print("\n" + "=" * 80)
    print("RANK OVERLAP (JACCARD @ 10) & HYBRID COMPOSITION")
    print("=" * 80)
    print(f"BM25 vs. Semantic Overlap:   {three_way['mean_jaccard_bm25_semantic_at_10']:.4f}")
    print(f"BM25 vs. Hybrid Overlap:     {three_way['mean_jaccard_bm25_hybrid_at_10']:.4f}")
    print(f"Semantic vs. Hybrid Overlap: {three_way['mean_jaccard_semantic_hybrid_at_10']:.4f}")
    print("-" * 80)
    print(f"Hybrid Top-10 Composition:")
    print(f"  - Mutual Hits (supported by BOTH retrievers): {three_way['mean_hybrid_mutual_hit_percentage']:.1f}%")
    print(f"  - BM25 Exclusive Hits:                        {three_way['mean_hybrid_bm25_only_percentage']:.1f}%")
    print(f"  - Semantic Exclusive Hits:                    {three_way['mean_hybrid_semantic_only_percentage']:.1f}%")

    print("\n" + "=" * 80)
    print("FORMAL EVALUATION STATUS")
    print("=" * 80)
    if not bm25_eval["metrics"]["labels_available"]:
        print("[NOTICE: RELEVANCE ANNOTATIONS PENDING]")
        print("Queries template does not contain verified human legal labels.")
        print("Per academic integrity rules, precision/recall metrics are marked PENDING.")
    else:
        for m in ["mean_mrr_10", "mean_recall_5", "mean_recall_10", "mean_ndcg_10", "mean_precision_10"]:
            print(f"  {m:18}: BM25={bm25_eval['metrics'].get(m)} | Semantic={sem_eval['metrics'].get(m)} | Hybrid={hyb_eval['metrics'].get(m)}")

    print("\n" + "=" * 80)
    print("QUERY-BY-QUERY TOP HYBRID RESULTS")
    print("=" * 80)

    for q in queries:
        qid = q["query_id"]
        qtext = q["query_text"]
        print(f"\n>>> [{qid}] \"{qtext}\"")
        q_comp = three_way["queries"][qid]["hybrid_composition_at_10"]
        print(f"    Composition: {q_comp['mutual_hits']} mutual, {q_comp['bm25_only_hits']} BM25-only, {q_comp['semantic_only_hits']} semantic-only")

        top_hits = hyb_eval["query_results"][qid]["results"][:3]
        for h in top_hits:
            b_rank = f"#{h.get('bm25_rank')}" if h.get("bm25_rank") else "N/A"
            s_rank = f"#{h.get('semantic_rank')}" if h.get("semantic_rank") else "N/A"
            title = h.get("case_name") or "Unknown"
            cit = h.get("citation") or "N/A"
            snip = h.get("evidence_chunk_snippet") or h.get("snippet") or ""
            print(f"    [{h['rank']}] RRF Score: {h['rrf_score']:.6f} (BM25: {b_rank}, Semantic: {s_rank}) | {cit} | {title[:45]}")
            print(f"         Snippet: \"{snip[:90]}...\"")

    # 8. Save JSON
    output_payload = {
        "evaluation_config": {
            "mode": args.mode,
            "top_k": args.top_k,
            "rrf_k": args.rrf_k,
            "bm25_weight": args.bm25_weight,
            "semantic_weight": args.semantic_weight,
        },
        "bm25_metrics": bm25_eval["metrics"],
        "semantic_metrics": sem_eval["metrics"],
        "hybrid_metrics": hyb_eval["metrics"],
        "three_way_analysis": three_way,
        "bm25_results": bm25_eval["query_results"],
        "semantic_results": sem_eval["query_results"],
        "hybrid_results": hyb_eval["query_results"],
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2, ensure_ascii=False)

    print(f"\nSaved raw 3-way evaluation results to: {args.output_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
