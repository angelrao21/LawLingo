"""
demo_search_top5.py - Terminal Demonstration of Top-5 BM25, Semantic, and Hybrid Retrieval with Ranks.

Demonstrates:
  1. Top-5 from BM25 (Lexical keyword matching, natively case-diversified)
  2. Top-5 from Semantic (Dense embedding cosine similarity, natively case-diversified)
  3. Top-5 from Hybrid (Reciprocal Rank Fusion with component rank tracking, natively case-diversified)
  4. Unified Rank Comparison Matrix

Usage:
  python3 scripts/demo_search_top5.py --query "anticipatory bail and personal liberty"
  python3 scripts/demo_search_top5.py --query "anticipatory bail and personal liberty" --mode document
  python3 scripts/demo_search_top5.py --query "Section 498A cruelty and matrimonial disputes"
"""

import os
import sys
import time
import argparse
from typing import List, Dict, Any

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.hybrid_retriever import HybridRetriever


def format_snippet(text: str, max_chars: int = 160) -> str:
    """Format and truncate snippet cleanly."""
    if not text:
        return "N/A"
    clean = " ".join(text.split())
    if len(clean) > max_chars:
        return clean[:max_chars] + "..."
    return clean


def format_pages(p_start: Any, p_end: Any) -> str:
    """Format page span."""
    if p_start is not None and p_end is not None:
        if p_start == p_end:
            return f"Page {p_start}"
        return f"Pages {p_start}-{p_end}"
    if p_start is not None:
        return f"Page {p_start}"
    return "N/A"


def print_banner(title: str):
    print("\n" + "=" * 92)
    print(f" {title}")
    print("=" * 92)


def print_section_header(title: str):
    print("\n" + "-" * 92)
    print(f" {title}")
    print("-" * 92)


def display_results(results: List[Dict[str, Any]], engine_type: str, mode: str):
    """Print results for an individual engine with clear rank display."""
    if not results:
        print("  Sorry, no particular judgment that relates to the corpus of 2023-2025.\n")
        return

    for r in results:
        rank = r.get("rank")
        title = r.get("case_name") or "N/A"
        citation = r.get("citation") or "N/A"
        item_id = r.get("chunk_id") if mode == "chunk" else (r.get("document_key") or r.get("case_id"))
        pages = format_pages(r.get("page_start"), r.get("page_end"))

        if engine_type == "BM25":
            score_str = f"BM25 Score: {r.get('score', 0.0):.4f}"
            snippet = format_snippet(r.get("snippet") or r.get("evidence_chunk_snippet") or "")
            print(f"  [Rank #{rank}] {score_str} | ID: {item_id}")
            print(f"      Case:     {title}")
            print(f"      Citation: {citation} | {pages}")
            print(f"      Evidence: \"{snippet}\"\n")

        elif engine_type == "SEMANTIC":
            score_str = f"Cosine Sim: {r.get('score', 0.0):.4f}"
            snippet = format_snippet(r.get("snippet") or r.get("evidence_chunk_snippet") or "")
            print(f"  [Rank #{rank}] {score_str} | ID: {item_id}")
            print(f"      Case:     {title}")
            print(f"      Citation: {citation} | {pages}")
            print(f"      Evidence: \"{snippet}\"\n")

        elif engine_type == "HYBRID":
            rrf_score = r.get("rrf_score", 0.0)
            bm25_r = f"Rank #{r['bm25_rank']}" if r.get("bm25_rank") is not None else "Not in top 50"
            sem_r = f"Rank #{r['semantic_rank']}" if r.get("semantic_rank") is not None else "Not in top 50"
            snippet = format_snippet(r.get("snippet") or r.get("evidence_chunk_snippet") or "")
            print(f"  [Hybrid Rank #{rank}] RRF Score: {rrf_score:.6f}")
            print(f"      Component Tracking: BM25 -> {bm25_r} | Semantic -> {sem_r}")
            print(f"      ID:       {item_id}")
            print(f"      Case:     {title}")
            print(f"      Citation: {citation} | {pages}")
            print(f"      Evidence: \"{snippet}\"\n")


def print_comparison_table(
    hybrid_hits: List[Dict[str, Any]],
    mode: str,
):
    """Print a clean rank comparison matrix for hybrid hits."""
    print_section_header("RANK COMPARISON MATRIX (TOP HYBRID CANDIDATES VS. COMPONENT RANKS)")

    id_key = "chunk_id" if mode == "chunk" else "document_key"

    header = f" {'Hybrid Rank':<12} | {'ID':<22} | {'BM25 Rank':<12} | {'Semantic Rank':<14} | {'RRF Score':<10} | {'Case Title':<20}"
    print(header)
    print("-" * len(header))

    for r in hybrid_hits[:5]:
        h_rank = f"#{r['rank']}"
        item_id = str(r.get(id_key) or "N/A")[:22]
        b_r = f"#{r['bm25_rank']}" if r.get("bm25_rank") is not None else ">50"
        s_r = f"#{r['semantic_rank']}" if r.get("semantic_rank") is not None else ">50"
        rrf = f"{r.get('rrf_score', 0.0):.6f}"
        case_title = str(r.get("case_name") or "N/A")[:20]

        print(f" {h_rank:<12} | {item_id:<22} | {b_r:<12} | {s_r:<14} | {rrf:<10} | {case_title:<20}")
    print("-" * len(header))


def main():
    parser = argparse.ArgumentParser(description="Demonstrate Top-5 BM25, Semantic, and Hybrid Legal Search with Ranks")
    parser.add_argument(
        "--query",
        "-q",
        type=str,
        default="anticipatory bail and personal liberty",
        help="Natural language legal query to demonstrate",
    )
    parser.add_argument(
        "--mode",
        "-m",
        choices=["chunk", "document"],
        default="chunk",
        help="Retrieval granularity: 'chunk' (passage level) or 'document' (case level)",
    )
    parser.add_argument(
        "--top-k",
        "-k",
        type=int,
        default=5,
        help="Number of top candidates to display (default: 5)",
    )
    parser.add_argument(
        "--no-diversify",
        action="store_true",
        help="Disable automatic case diversification (allow multiple chunks from the same judgment)",
    )

    args = parser.parse_args()
    diversify_flag = not args.no_diversify

    print_banner("LAWSLINGO: 3-WAY RETRIEVAL DEMO (BM25 vs. SEMANTIC vs. HYBRID RRF)")
    print(f"Query: \"{args.query}\"")
    div_status = "Natively Diversified (Max 1 chunk per judgment)" if (args.mode == "chunk" and diversify_flag) else "Raw undiversified"
    print(f"Mode:  {args.mode.upper()} LEVEL ({div_status}) | Top-K: {args.top_k}")

    # 1. Load Retrievers
    print("\nLoading precomputed indexes into memory...")
    t_start_load = time.time()
    hybrid = HybridRetriever.load(
        bm25_dir="data/indexes/bm25",
        semantic_dir="data/indexes/semantic",
        source_lookup_path="data/processed/source_lookup.parquet",
        rrf_k=60,
    )
    load_time = time.time() - t_start_load
    print(f"✓ Indexes loaded successfully in {load_time:.2f}s (Zero external API calls, 100% deterministic)")

    # 2. Run BM25 directly via engine (natively diversified)
    t0 = time.time()
    bm25_results = hybrid.bm25.retrieve(args.query, top_k=args.top_k, mode=args.mode, diversify=diversify_flag)
    bm25_ms = (time.time() - t0) * 1000.0

    # 3. Run Semantic directly via engine (natively diversified)
    t0 = time.time()
    semantic_results = hybrid.semantic.retrieve(
        args.query, top_k=args.top_k, mode=args.mode, diversify=diversify_flag, min_similarity=0.32
    )
    semantic_ms = (time.time() - t0) * 1000.0

    # 4. Run Hybrid directly via engine (natively diversified)
    t0 = time.time()
    hybrid_results = hybrid.retrieve(
        args.query, top_k=args.top_k, mode=args.mode, diversify=diversify_flag, min_similarity=0.32
    )
    hybrid_ms = (time.time() - t0) * 1000.0

    if not bm25_results and not semantic_results and not hybrid_results:
        print("\n" + "=" * 92)
        print(" Sorry, no particular judgment that relates to the corpus of 2023-2025.")
        print("=" * 92 + "\n")
        return

    # -------------------------------------------------------------------------
    # PART 1: BM25 TOP 5
    # -------------------------------------------------------------------------
    print_section_header(f"1. TOP {args.top_k} BM25 RESULTS (Lexical Keyword Matching — Latency: {bm25_ms:.2f} ms)")
    display_results(bm25_results, "BM25", args.mode)

    # -------------------------------------------------------------------------
    # PART 2: SEMANTIC TOP 5
    # -------------------------------------------------------------------------
    print_section_header(f"2. TOP {args.top_k} SEMANTIC RESULTS (Dense Embeddings Cosine Sim — Latency: {semantic_ms:.2f} ms)")
    display_results(semantic_results, "SEMANTIC", args.mode)

    # -------------------------------------------------------------------------
    # PART 3: HYBRID TOP 5
    # -------------------------------------------------------------------------
    print_section_header(f"3. TOP {args.top_k} HYBRID RESULTS (Reciprocal Rank Fusion k=60 — Latency: {hybrid_ms:.2f} ms)")
    display_results(hybrid_results, "HYBRID", args.mode)

    # -------------------------------------------------------------------------
    # PART 4: RANK COMPARISON MATRIX
    # -------------------------------------------------------------------------
    print_comparison_table(hybrid_results, args.mode)

    print("\n" + "=" * 92)
    print("DEMO SUMMARY & OBSERVATION:")
    print(f"  • BM25 Execution:     {bm25_ms:.2f} ms")
    print(f"  • Semantic Execution: {semantic_ms:.2f} ms")
    print(f"  • Hybrid Execution:   {hybrid_ms:.2f} ms")
    print("  • Native Engine Diversification: Enabled by default across BM25, Semantic, and Hybrid.")
    print("    Each result represents the single best passage from a distinct Supreme Court judgment.")
    print("=" * 92 + "\n")


if __name__ == "__main__":
    main()
