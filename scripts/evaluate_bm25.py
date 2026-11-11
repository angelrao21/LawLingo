"""
evaluate_bm25.py - Evaluation workflow for LawLingo BM25 Retrieval Baseline.

Supports:
- Evaluation on query sets with manual relevance grades (0: Not relevant, 1: Partially, 2: Relevant, 3: Highly).
- Metrics: Recall@5, Recall@10, MRR@10, nDCG@10, Precision@10.
- Handles unannotated templates gracefully with smoke-test execution and transparent status reporting.
"""

import os
import sys
import math
import argparse
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.bm25_retriever import BM25Retriever


def compute_ndcg_at_k(retrieved_keys, ground_truth_dict, k=10):
    """Compute Normalized Discounted Cumulative Gain at rank K."""
    dcg = 0.0
    for i, key in enumerate(retrieved_keys[:k]):
        rel = ground_truth_dict.get(key, 0)
        gain = (2 ** rel) - 1
        dcg += gain / math.log2(i + 2)

    # Ideal DCG
    ideal_rels = sorted(ground_truth_dict.values(), reverse=True)[:k]
    idcg = 0.0
    for i, rel in enumerate(ideal_rels):
        gain = (2 ** rel) - 1
        idcg += gain / math.log2(i + 2)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def evaluate_retrieval(
    retriever: BM25Retriever,
    queries_df: pd.DataFrame,
    top_k: int = 10,
    rel_threshold: int = 2,
):
    """
    Run evaluation across query set.
    """
    has_labels = queries_df["relevance_grade"].notna().any() and (queries_df["relevance_grade"] != "").any()

    grouped = queries_df.groupby(["query_id", "query_text"])

    print("=" * 80)
    print(f"LAWSLINGO BM25 RETRIEVAL EVALUATION ({len(grouped)} Queries)")
    print("=" * 80)

    if not has_labels:
        print("\n[NOTICE: NO VERIFIED GROUND-TRUTH RELEVANCE LABELS]")
        print("Queries template does not contain verified relevance annotations.")
        print("Per academic integrity standards, metric numbers (MRR, nDCG, Recall) will NOT be fabricated.")
        print("Executing retrieval smoke-test to demonstrate retrieval outputs:\n")

        for (qid, qtext), group in grouped:
            print(f"\n--- [{qid}] \"{qtext}\" ---")
            results = retriever.retrieve(qtext, top_k=5, mode="document")
            if not results:
                print("  No matching documents found.")
                continue
            for r in results:
                print(f"  Rank {r['rank']}: Score {r['score']:.4f} | {r['citation']} | {r['case_name'][:55]}")
                print(f"         Evidence (Pages {r['page_start']}-{r['page_end']}): \"{r['evidence_chunk_snippet'][:120]}...\"")

        print("\n" + "=" * 80)
        print("Evaluation smoke-test complete. Relevance annotation required for formal metrics.")
        print("=" * 80)
        return None

    # Calculate metrics when labels exist
    mrr_list = []
    recall_5_list = []
    recall_10_list = []
    ndcg_10_list = []
    prec_10_list = []

    for (qid, qtext), group in grouped:
        gt_dict = {}
        relevant_keys = set()
        for _, row in group.iterrows():
            if pd.notna(row["relevance_grade"]):
                grade = int(row["relevance_grade"])
                dkey = row["document_key"]
                gt_dict[dkey] = grade
                if grade >= rel_threshold:
                    relevant_keys.add(dkey)

        results = retriever.retrieve(qtext, top_k=top_k, mode="document")
        retrieved_keys = [r["document_key"] for r in results]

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

    metrics = {
        "queries_count": len(grouped),
        "mean_mrr_10": round(float(np.mean(mrr_list)), 4),
        "mean_recall_5": round(float(np.mean(recall_5_list)), 4),
        "mean_recall_10": round(float(np.mean(recall_10_list)), 4),
        "mean_ndcg_10": round(float(np.mean(ndcg_10_list)), 4),
        "mean_precision_10": round(float(np.mean(prec_10_list)), 4),
    }

    print("\n--- FORMAL RETRIEVAL METRICS ---")
    for k, v in metrics.items():
        print(f"  {k}: {v}")
    print("=" * 80)
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate LawLingo BM25 Retrieval Baseline")
    parser.add_argument(
        "--queries-file",
        type=str,
        default="data/evaluation/queries_template.csv",
        help="Path to evaluation queries CSV",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default="data/indexes/bm25",
        help="Path to serialized BM25 index directory",
    )
    parser.add_argument(
        "--lookup-path",
        type=str,
        default="data/processed/source_lookup.parquet",
        help="Path to source lookup table",
    )
    parser.add_argument("--top-k", type=int, default=10, help="Evaluation rank depth")
    parser.add_argument("--threshold", type=int, default=2, help="Relevance grade threshold (>= threshold is relevant)")

    args = parser.parse_args()

    if not os.path.exists(args.queries_file):
        print(f"Error: Queries file not found: {args.queries_file}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.index_dir):
        print(f"Error: Index directory not found: {args.index_dir}", file=sys.stderr)
        sys.exit(1)

    queries_df = pd.read_csv(args.queries_file)
    retriever = BM25Retriever.load(args.index_dir, source_lookup_path=args.lookup_path)

    evaluate_retrieval(
        retriever=retriever,
        queries_df=queries_df,
        top_k=args.top_k,
        rel_threshold=args.threshold,
    )


if __name__ == "__main__":
    main()
