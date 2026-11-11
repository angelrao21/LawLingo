"""
search_hybrid.py - CLI tool for LawLingo Hybrid Legal Retrieval (BM25 + Semantic via RRF).

Usage:
    python scripts/search_hybrid.py --query "anticipatory bail and personal liberty" --top-k 10
    python scripts/search_hybrid.py --query "Section 498A cruelty and matrimonial disputes" --top-k 10
    python scripts/search_hybrid.py --query "quashing of criminal proceedings" --top-k 10
    python scripts/search_hybrid.py --query "Article 21 personal liberty" --mode document --top-k 5
"""

import os
import sys
import json
import time
import argparse
from typing import List, Dict, Any

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.hybrid_retriever import HybridRetriever


def format_rank_display(rank: Any) -> str:
    """Format component rank or return readable fallback."""
    if rank is None:
        return "Not in top candidates"
    return f"Rank #{rank}"


def format_pages_display(p_start: Any, p_end: Any) -> str:
    """Format page range display."""
    if p_start is not None and p_end is not None:
        if p_start == p_end:
            return f"Page {p_start}"
        return f"Pages {p_start}–{p_end}"
    if p_start is not None:
        return f"Page {p_start}"
    return "N/A"


def print_terminal_results(
    query: str,
    mode: str,
    top_k: int,
    results: List[Dict[str, Any]],
    bm25_candidate_count: int,
    sem_candidate_count: int,
    elapsed_time_s: float,
    verbose: bool = False,
    rrf_k: int = 60,
    w_bm25: float = 1.0,
    w_sem: float = 1.0,
):
    """Render structured, readable terminal output as specified in project requirements."""
    print("=" * 80)
    print("LAW LINGO — HYBRID LEGAL RETRIEVAL (BM25 + SEMANTIC RRF)")
    print("=" * 80)
    print(f"Query: {query}")
    print(f"Mode:  {mode}")
    print(f"Top K: {top_k}")
    print(f"Fusion Configuration: RRF k={rrf_k}, w_bm25={w_bm25}, w_semantic={w_sem}")
    print("-" * 80)

    if not results:
        print("\n" + "=" * 80)
        print("Sorry, no particular judgment that relates to the corpus of 2023-2025.")
        print("=" * 80)
        return

    for r in results:
        rank = r["rank"]
        title = r.get("case_name") or "N/A"
        citation = r.get("citation") or "N/A"
        judgment_id = r.get("case_id") or r.get("document_key") or "N/A"
        chunk_id = r.get("chunk_id") or r.get("evidence_chunk_id") or "N/A"
        year = r.get("judgment_year") if r.get("judgment_year") is not None else "N/A"
        pages = format_pages_display(r.get("page_start"), r.get("page_end"))

        bm25_rank_str = format_rank_display(r.get("bm25_rank"))
        sem_rank_str = format_rank_display(r.get("semantic_rank"))
        rrf_score_str = f"{r.get('rrf_score', 0.0):.6f}"

        evidence = r.get("snippet") or r.get("evidence_chunk_snippet") or "N/A"

        print(f"\n[{rank}] Judgment title: {title}")
        print(f"    Citation:       {citation}")
        print(f"    Judgment ID:    {judgment_id}")
        print(f"    Chunk ID:       {chunk_id}")
        print(f"    Year:           {year}")
        print(f"    Pages:          {pages}")
        print(f"    BM25 Rank:      {bm25_rank_str}")
        print(f"    Semantic Rank:  {sem_rank_str}")
        print(f"    RRF Score:      {rrf_score_str}")

        if verbose:
            contribs = ", ".join(r.get("contributing_retrievers", []))
            bm25_raw = f"{r.get('bm25_score'):.4f}" if r.get("bm25_score") is not None else "N/A"
            sem_raw = f"{r.get('semantic_score'):.4f}" if r.get("semantic_score") is not None else "N/A"
            bm25_c = f"{r.get('bm25_rrf_contribution', 0.0):.6f}"
            sem_c = f"{r.get('semantic_rrf_contribution', 0.0):.6f}"
            print(f"    Retriever Contribution: [{contribs}] (BM25: {bm25_c} | Semantic: {sem_c})")
            print(f"    Raw Component Scores:   BM25: {bm25_raw} | Semantic Cosine: {sem_raw}")

        print(f"    Evidence:       \"{evidence}\"")

    print("\n" + "-" * 80)
    print(f"BM25 candidates:     {bm25_candidate_count}")
    print(f"Semantic candidates: {sem_candidate_count}")
    print(f"Hybrid results:      {len(results)}")
    print(f"Execution time:      {elapsed_time_s * 1000.0:.2f} ms ({elapsed_time_s:.4f} s)")
    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="LawLingo Hybrid Legal Retrieval CLI")
    parser.add_argument("--query", "-q", type=str, required=True, help="Natural language legal query")
    parser.add_argument("--top-k", "-k", type=int, default=10, help="Number of results to return (default: 10)")
    parser.add_argument(
        "--mode",
        "-m",
        choices=["chunk", "document"],
        default="chunk",
        help="Retrieval mode: 'chunk' (passage level) or 'document' (case level)",
    )
    parser.add_argument(
        "--candidate-depth",
        "-d",
        type=int,
        default=None,
        help="Number of candidates to fetch from each retriever (default: max(top_k * 5, 50))",
    )
    parser.add_argument("--rrf-k", type=int, default=60, help="RRF smoothing constant (default: 60)")
    parser.add_argument("--bm25-weight", type=float, default=1.0, help="BM25 fusion weight (default: 1.0)")
    parser.add_argument("--semantic-weight", type=float, default=1.0, help="Semantic fusion weight (default: 1.0)")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print detailed component ranks and contributions")
    parser.add_argument("--json", action="store_true", help="Output pure JSON format")
    parser.add_argument("--bm25-dir", type=str, default="data/indexes/bm25", help="Path to BM25 index directory")
    parser.add_argument("--semantic-dir", type=str, default="data/indexes/semantic", help="Path to Semantic index directory")
    parser.add_argument(
        "--lookup-path",
        type=str,
        default="data/processed/source_lookup.parquet",
        help="Path to source lookup table",
    )
    parser.add_argument("--output-file", "-o", type=str, default=None, help="Optional path to write output file")

    args = parser.parse_args()

    # 1. Load Hybrid Retriever
    t_start = time.time()
    try:
        retriever = HybridRetriever.load(
            bm25_dir=args.bm25_dir,
            semantic_dir=args.semantic_dir,
            source_lookup_path=args.lookup_path,
            rrf_k=args.rrf_k,
            w_bm25=args.bm25_weight,
            w_semantic=args.semantic_weight,
        )
    except Exception as e:
        print(f"Error loading indexes: {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Determine Candidate Depth
    depth = args.candidate_depth
    if depth is None:
        depth = max(args.top_k * HybridRetriever.DEFAULT_CANDIDATE_DEPTH_MULTIPLIER, HybridRetriever.MIN_CANDIDATE_DEPTH)

    # 3. Execute Candidate Retrieval & Measure Component Counts
    t_ret_start = time.time()
    bm25_candidates = retriever.bm25.retrieve(args.query, top_k=depth, mode=args.mode)
    semantic_candidates = retriever.semantic.retrieve(args.query, top_k=depth, mode=args.mode, min_similarity=0.32)

    results = retriever._fuse_candidates(
        bm25_candidates=bm25_candidates,
        semantic_candidates=semantic_candidates,
        top_k=args.top_k,
        mode=args.mode,
        rrf_k=args.rrf_k,
        w_bm25=args.bm25_weight,
        w_semantic=args.semantic_weight,
        min_similarity=0.32,
    )
    t_elapsed = time.time() - t_ret_start

    # 4. Format & Display Results
    if args.json:
        output_payload = {
            "query": args.query,
            "mode": args.mode,
            "top_k": args.top_k,
            "fusion_config": {
                "rrf_k": args.rrf_k,
                "w_bm25": args.bm25_weight,
                "w_semantic": args.semantic_weight,
                "candidate_depth": depth,
            },
            "candidate_counts": {
                "bm25": len(bm25_candidates),
                "semantic": len(semantic_candidates),
                "hybrid": len(results),
            },
            "execution_time_ms": round(t_elapsed * 1000.0, 2),
            "results": results,
            "message": "Sorry, no particular judgment that relates to the corpus of 2023-2025." if not results else None,
        }
        json_str = json.dumps(output_payload, indent=2, ensure_ascii=False)
        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                f.write(json_str)
            print(f"JSON results saved to {args.output_file}")
        else:
            print(json_str)
    else:
        print_terminal_results(
            query=args.query,
            mode=args.mode,
            top_k=args.top_k,
            results=results,
            bm25_candidate_count=len(bm25_candidates),
            sem_candidate_count=len(semantic_candidates),
            elapsed_time_s=t_elapsed,
            verbose=args.verbose,
            rrf_k=args.rrf_k,
            w_bm25=args.bm25_weight,
            w_sem=args.semantic_weight,
        )
        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"Results also saved to {args.output_file}")


if __name__ == "__main__":
    main()
