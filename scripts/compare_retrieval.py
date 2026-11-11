"""
compare_retrieval.py - Side-by-side comparison workflow for LawLingo: BM25 vs. Non-Generative Semantic Retrieval.

Evaluates both systems under identical query inputs, document-level evaluation units,
and ground-truth relevance annotations (when available).
Generates rank overlap statistics, score distributions, and evidence comparisons.
"""

import os
import sys
import math
import json
import time
import argparse
import numpy as np
import pandas as pd
from typing import Dict, List, Any, Optional

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever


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


def evaluate_system(
    retriever,
    system_name: str,
    queries: List[Dict[str, str]],
    ground_truth: Optional[pd.DataFrame] = None,
    top_k: int = 10,
    rel_threshold: int = 2,
) -> Dict[str, Any]:
    """
    Run retrieval for a set of queries and calculate metrics if verified labels exist.
    """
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
        res = retriever.retrieve(qtext, top_k=top_k, mode="document")
        lat = (time.time() - t0) * 1000.0
        latencies.append(lat)

        results_by_query[qid] = {
            "query_text": qtext,
            "latency_ms": round(lat, 2),
            "results": res,
        }

    metrics = {
        "system": system_name,
        "queries_evaluated": len(queries),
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

            retrieved_keys = [r["document_key"] for r in results_by_query[qid]["results"]]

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


def compute_overlap_metrics(
    bm25_results: Dict[str, Any],
    sem_results: Dict[str, Any],
    top_k: int = 10,
) -> Dict[str, Any]:
    """Compute Jaccard similarity and rank overlap between BM25 and Semantic Retrieval."""
    overlap_by_query = {}
    jaccards_5 = []
    jaccards_10 = []
    intersection_sizes_10 = []

    for qid, bm25_data in bm25_results.items():
        if qid not in sem_results:
            continue
        sem_data = sem_results[qid]

        bm25_keys_5 = [r["document_key"] for r in bm25_data["results"][:5]]
        sem_keys_5 = [r["document_key"] for r in sem_data["results"][:5]]

        bm25_keys_10 = [r["document_key"] for r in bm25_data["results"][:top_k]]
        sem_keys_10 = [r["document_key"] for r in sem_data["results"][:top_k]]

        set_b5 = set(bm25_keys_5)
        set_s5 = set(sem_keys_5)
        union_5 = set_b5.union(set_s5)
        jaccard_5 = len(set_b5.intersection(set_s5)) / len(union_5) if union_5 else 0.0

        set_b10 = set(bm25_keys_10)
        set_s10 = set(sem_keys_10)
        union_10 = set_b10.union(set_s10)
        inter_10 = set_b10.intersection(set_s10)
        jaccard_10 = len(inter_10) / len(union_10) if union_10 else 0.0

        jaccards_5.append(jaccard_5)
        jaccards_10.append(jaccard_10)
        intersection_sizes_10.append(len(inter_10))

        overlap_by_query[qid] = {
            "query_text": bm25_data["query_text"],
            "intersection_count_at_10": len(inter_10),
            "jaccard_at_5": round(jaccard_5, 4),
            "jaccard_at_10": round(jaccard_10, 4),
            "shared_document_keys": sorted(list(inter_10)),
            "bm25_exclusive_keys": sorted(list(set_b10 - set_s10)),
            "semantic_exclusive_keys": sorted(list(set_s10 - set_b10)),
        }

    return {
        "mean_jaccard_at_5": round(float(np.mean(jaccards_5)), 4) if jaccards_5 else 0.0,
        "mean_jaccard_at_10": round(float(np.mean(jaccards_10)), 4) if jaccards_10 else 0.0,
        "mean_intersection_count_at_10": round(float(np.mean(intersection_sizes_10)), 2) if intersection_sizes_10 else 0.0,
        "queries": overlap_by_query,
    }


def main():
    parser = argparse.ArgumentParser(description="LawLingo BM25 vs. Semantic Retrieval Comparison")
    parser.add_argument(
        "--bm25-dir",
        type=str,
        default="data/indexes/bm25",
        help="Path to serialized BM25 index directory",
    )
    parser.add_argument(
        "--semantic-dir",
        type=str,
        default="data/indexes/semantic",
        help="Path to serialized Semantic index directory",
    )
    parser.add_argument(
        "--lookup-path",
        type=str,
        default="data/processed/source_lookup.parquet",
        help="Path to source lookup table",
    )
    parser.add_argument(
        "--queries-file",
        type=str,
        default="data/evaluation/queries_template.csv",
        help="Path to queries CSV",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Retrieval top-k rank depth")
    parser.add_argument(
        "--output-json",
        type=str,
        default="data/reports/retrieval_comparison_results.json",
        help="Output JSON file for comparison results",
    )

    args = parser.parse_args()

    print("=" * 80)
    print("LAWSLINGO RETRIEVAL COMPARISON: BM25 VS. NON-GENERATIVE SEMANTIC")
    print("=" * 80)

    # 1. Load Retrievers
    print(f"Loading BM25 index from: {args.bm25_dir}")
    bm25 = BM25Retriever.load(args.bm25_dir, source_lookup_path=args.lookup_path)

    print(f"Loading Semantic index from: {args.semantic_dir}")
    semantic = SemanticRetriever.load(args.semantic_dir, source_lookup_path=args.lookup_path)

    # 2. Load Queries
    if os.path.exists(args.queries_file):
        df_q = pd.read_csv(args.queries_file)
        unique_q = df_q[["query_id", "query_text"]].drop_duplicates().to_dict(orient="records")
        queries = unique_q
        ground_truth = df_q
    else:
        print(f"Queries file '{args.queries_file}' not found. Using standard benchmark queries.")
        queries = BENCHMARK_QUERIES
        ground_truth = None

    print(f"Executing comparison on {len(queries)} queries...")

    # 3. Evaluate BM25
    bm25_eval = evaluate_system(
        retriever=bm25,
        system_name="BM25",
        queries=queries,
        ground_truth=ground_truth,
        top_k=args.top_k,
    )

    # 4. Evaluate Semantic
    semantic_eval = evaluate_system(
        retriever=semantic,
        system_name="Semantic (all-MiniLM-L6-v2)",
        queries=queries,
        ground_truth=ground_truth,
        top_k=args.top_k,
    )

    # 5. Overlap & Agreement Analysis
    overlap = compute_overlap_metrics(
        bm25_eval["query_results"],
        semantic_eval["query_results"],
        top_k=args.top_k,
    )

    # 6. Display Summary
    print("\n" + "=" * 80)
    print("SYSTEM LATENCY & OPERATIONAL METRICS")
    print("=" * 80)
    print(f"BM25 Mean Query Latency:     {bm25_eval['metrics']['mean_latency_ms']:.2f} ms")
    print(f"Semantic Mean Query Latency: {semantic_eval['metrics']['mean_latency_ms']:.2f} ms")
    print(f"Mean Jaccard Similarity @ 5:  {overlap['mean_jaccard_at_5']:.4f}")
    print(f"Mean Jaccard Similarity @ 10: {overlap['mean_jaccard_at_10']:.4f}")
    print(f"Mean Overlapping Docs @ 10:   {overlap['mean_intersection_count_at_10']} / {args.top_k}")

    print("\n" + "=" * 80)
    print("DETAILED QUERY-BY-QUERY RETRIEVAL COMPARISON")
    print("=" * 80)

    for q in queries:
        qid = q["query_id"]
        qtext = q["query_text"]
        print(f"\n>>> QUERY [{qid}]: \"{qtext}\"")
        q_overlap = overlap["queries"].get(qid, {})
        print(f"    Overlap @ 10: {q_overlap.get('intersection_count_at_10', 0)} shared cases (Jaccard: {q_overlap.get('jaccard_at_10', 0.0)})")

        print("    [Top 3 BM25 Hits]:")
        for r in bm25_eval["query_results"][qid]["results"][:3]:
            print(f"      Rank {r['rank']} (Score {r['score']:.4f}) | {r['citation']} | {r['case_name'][:50]}")
            print(f"             Snippet: \"{r['evidence_chunk_snippet'][:95]}...\"")

        print("    [Top 3 Semantic Hits]:")
        for r in semantic_eval["query_results"][qid]["results"][:3]:
            print(f"      Rank {r['rank']} (Cosine {r['score']:.4f}) | {r['citation']} | {r['case_name'][:50]}")
            print(f"             Snippet: \"{r['evidence_chunk_snippet'][:95]}...\"")

    # 7. Save JSON artifacts
    output_data = {
        "bm25_metrics": bm25_eval["metrics"],
        "semantic_metrics": semantic_eval["metrics"],
        "overlap_metrics": overlap,
        "bm25_results": bm25_eval["query_results"],
        "semantic_results": semantic_eval["query_results"],
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"\nComplete comparison results saved to: {args.output_json}")
    print("=" * 80)


if __name__ == "__main__":
    main()
