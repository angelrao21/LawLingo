"""
view_chunks.py - Simple CLI tool to inspect and view legal chunks in LawLingo.

Usage:
    python3 scripts/view_chunks.py                      # View first 3 chunks
    python3 scripts/view_chunks.py --limit 5            # View first 5 chunks
    python3 scripts/view_chunks.py --random             # View 3 random chunks
    python3 scripts/view_chunks.py --chunk-id ID        # View a specific chunk by ID
    python3 scripts/view_chunks.py --case 2025_INSC_1114 # View chunks from a specific case
    python3 scripts/view_chunks.py --keyword "bail"     # View chunks matching a word
"""

import os
import sys
import argparse
import pandas as pd


def print_chunk(row, meta=None):
    cid = row.get("chunk_id", "N/A")
    dkey = row.get("document_key", "N/A")
    cidx = row.get("chunk_index", "N/A")
    p_start = row.get("page_start", "N/A")
    p_end = row.get("page_end", "N/A")
    p_str = f"Page {p_start}" if p_start == p_end else f"Pages {p_start}–{p_end}"
    chars = f"Chars {row.get('start_char', 0)} to {row.get('end_char', 0)}"

    print("=" * 80)
    print(f"CHUNK ID:      {cid}")
    print(f"CASE KEY:      {dkey} (Chunk #{cidx})")
    print(f"LOCATION:      {p_str} | {chars}")

    if meta is not None:
        title = meta.get("case_name") or "Unknown"
        cit = meta.get("citation") or "N/A"
        date = meta.get("decision_date") or "N/A"
        bench = meta.get("judge") or "N/A"
        print(f"CASE TITLE:    {title}")
        print(f"CITATION:      {cit} | Date: {date} | Bench: {bench}")
        print(f"SOURCE PDF:    {meta.get('source_pdf_path', 'N/A')}")

    print("-" * 80)
    text = row.get("chunk_text", "").strip()
    print(text)
    print("=" * 80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="View LawLingo Legal Chunks")
    parser.add_argument("--limit", "-n", type=int, default=3, help="Number of chunks to display (default: 3)")
    parser.add_argument("--chunk-id", "-c", type=str, default=None, help="Inspect a specific chunk ID")
    parser.add_argument("--case", type=str, default=None, help="View chunks belonging to a specific judgment key (e.g. 2025_INSC_1114)")
    parser.add_argument("--keyword", "-k", type=str, default=None, help="Filter chunks containing a specific keyword")
    parser.add_argument("--random", "-r", action="store_true", help="Sample random chunks")
    parser.add_argument("--chunks-path", type=str, default="data/processed/legal_chunks.parquet", help="Path to legal_chunks.parquet")
    parser.add_argument("--lookup-path", type=str, default="data/processed/source_lookup.parquet", help="Path to source_lookup.parquet")

    args = parser.parse_args()

    if not os.path.exists(args.chunks_path):
        print(f"Error: Chunks file not found at {args.chunks_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading legal chunks from: {args.chunks_path}...")
    df_chunks = pd.read_parquet(args.chunks_path)
    total_count = len(df_chunks)
    print(f"Total legal chunks in database: {total_count:,}\n")

    # Load metadata lookup
    lookup = {}
    if os.path.exists(args.lookup_path):
        df_lookup = pd.read_parquet(args.lookup_path)
        lookup = df_lookup.set_index("document_key").to_dict(orient="index")

    # 1. Filter by specific chunk ID
    if args.chunk_id:
        match = df_chunks[df_chunks["chunk_id"] == args.chunk_id]
        if match.empty:
            print(f"No chunk found with ID: {args.chunk_id}")
        else:
            row = match.iloc[0].to_dict()
            meta = lookup.get(row.get("document_key"))
            print_chunk(row, meta)
        return

    # 2. Filter by case key
    if args.case:
        matches = df_chunks[df_chunks["document_key"] == args.case]
        if matches.empty:
            print(f"No chunks found for case: {args.case}")
        else:
            print(f"Found {len(matches)} chunks for case '{args.case}'. Showing first {args.limit}:\n")
            for _, r in matches.head(args.limit).iterrows():
                row = r.to_dict()
                meta = lookup.get(row.get("document_key"))
                print_chunk(row, meta)
        return

    # 3. Filter by keyword
    if args.keyword:
        kw = args.keyword.lower()
        matches = df_chunks[df_chunks["chunk_text"].str.lower().str.contains(kw, na=False)]
        print(f"Found {len(matches):,} chunks matching keyword '{args.keyword}'. Showing {min(args.limit, len(matches))}:\n")
        sample_df = matches.sample(min(args.limit, len(matches))) if args.random else matches.head(args.limit)
        for _, r in sample_df.iterrows():
            row = r.to_dict()
            meta = lookup.get(row.get("document_key"))
            print_chunk(row, meta)
        return

    # 4. Default: first N or random N chunks
    if args.random:
        sample = df_chunks.sample(min(args.limit, total_count))
    else:
        sample = df_chunks.head(args.limit)

    for _, r in sample.iterrows():
        row = r.to_dict()
        meta = lookup.get(row.get("document_key"))
        print_chunk(row, meta)


if __name__ == "__main__":
    main()
