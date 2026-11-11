"""
search_semantic.py - CLI tool to query the LawLingo Semantic Retrieval Engine.

Usage:
    python3 scripts/search_semantic.py --query "anticipatory bail and personal liberty" --top-k 10
    python3 scripts/search_semantic.py -q "Article 21 right to life" -m document -f json
"""

import os
import sys
import json
import argparse

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.semantic_retriever import SemanticRetriever


def format_terminal_chunk_result(res: dict) -> str:
    lines = [
        f"\n[{res['rank']}] Cosine Sim: {res['score']:.4f} | Chunk ID: {res['chunk_id']} | Document Key: {res['document_key']}",
        f"  Case Title:    {res['case_name']}",
        f"  Citation:      {res['citation'] or 'N/A'} (Case ID: {res['case_id'] or 'N/A'})",
        f"  Decision Date: {res['decision_date'] or 'N/A'} | Year: {res['judgment_year'] or 'N/A'} | Bench: {res['judge'] or 'N/A'}",
        f"  Disposal:      {res['disposal_nature'] or 'N/A'}",
        f"  Pages:         Page {res['page_start']} to {res['page_end']}",
        f"  Source Paths:  TXT: {res['source_text_path']} | PDF: {res['source_pdf_path']}",
        f"  Snippet:       \"{res['snippet']}\"",
        "-" * 80,
    ]
    return "\n".join(lines)


def format_terminal_doc_result(res: dict) -> str:
    lines = [
        f"\n[{res['rank']}] Case Cosine Sim: {res['score']:.4f} | Document Key: {res['document_key']}",
        f"  Case Title:       {res['case_name']}",
        f"  Citation:         {res['citation'] or 'N/A'} (Case ID: {res['case_id'] or 'N/A'})",
        f"  Decision Date:    {res['decision_date'] or 'N/A'} | Year: {res['judgment_year'] or 'N/A'} | Bench: {res['judge'] or 'N/A'}",
        f"  Disposal:         {res['disposal_nature'] or 'N/A'}",
        f"  Matching Chunks:  {res['matching_chunks_count']} chunks in judgment",
        f"  Evidence Chunk:   {res['evidence_chunk_id']} (Chunk Sim: {res['evidence_chunk_score']:.4f}, Pages {res['page_start']}-{res['page_end']})",
        f"  Source Paths:     TXT: {res['source_text_path']} | PDF: {res['source_pdf_path']}",
        f"  Evidence Snippet: \"{res['evidence_chunk_snippet']}\"",
        "-" * 80,
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Query LawLingo Semantic Retrieval Engine")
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
        "--format",
        "-f",
        choices=["terminal", "json"],
        default="terminal",
        help="Output format: 'terminal' for human-readable or 'json'",
    )
    parser.add_argument(
        "--index-dir",
        type=str,
        default="data/indexes/semantic",
        help="Path to serialized semantic index directory",
    )
    parser.add_argument(
        "--lookup-path",
        type=str,
        default="data/processed/source_lookup.parquet",
        help="Path to canonical source lookup metadata table",
    )
    parser.add_argument("--output-file", "-o", type=str, default=None, help="Optional path to write output file")

    args = parser.parse_args()

    # 1. Validate index directory
    if not os.path.exists(args.index_dir):
        print(f"Error: Semantic index directory '{args.index_dir}' does not exist.", file=sys.stderr)
        print("Please build the semantic index first by running: python3 scripts/build_semantic_index.py", file=sys.stderr)
        sys.exit(1)

    # 2. Load Retriever
    try:
        retriever = SemanticRetriever.load(args.index_dir, source_lookup_path=args.lookup_path)
    except Exception as e:
        print(f"Error loading semantic index: {e}", file=sys.stderr)
        sys.exit(1)

    # 3. Execute Search
    results = retriever.retrieve(
        query=args.query,
        top_k=args.top_k,
        mode=args.mode,
        min_similarity=0.32,
    )

    # 4. Output Results
    if args.format == "json":
        json_output = json.dumps(
            {
                "query": args.query,
                "top_k": args.top_k,
                "mode": args.mode,
                "results_count": len(results),
                "results": results,
            },
            indent=2,
        )
        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                f.write(json_output)
            print(f"Saved {len(results)} results to {args.output_file}")
        else:
            print(json_output)
    else:
        print("=" * 80)
        print(f"LAWSLINGO SEMANTIC RETRIEVAL — RESULTS ({len(results)} matches)")
        print(f"Query: \"{args.query}\"")
        print(f"Mode:  {args.mode.upper()} LEVEL (Cosine Similarity)")
        print("=" * 80)

        if not results:
            print("\n" + "=" * 80)
            print("Sorry, no particular judgment that relates to the corpus of 2023-2025.")
            print("=" * 80)
        else:
            for res in results:
                if args.mode == "chunk":
                    print(format_terminal_chunk_result(res))
                else:
                    print(format_terminal_doc_result(res))

        if args.output_file:
            with open(args.output_file, "w", encoding="utf-8") as f:
                json.dump(results, f, indent=2)
            print(f"Saved results to {args.output_file}")


if __name__ == "__main__":
    main()
