"""
build_bm25_index.py - Build and serialize BM25 index for LawLingo legal corpus.

Usage:
    python3 scripts/build_bm25_index.py [--chunks-path PATH] [--lookup-path PATH] [--output-dir DIR]
"""

import os
import sys
import time
import argparse
import pandas as pd

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.retrieval.bm25_retriever import BM25Retriever


def main():
    parser = argparse.ArgumentParser(description="Build LawLingo BM25 Legal Index")
    parser.add_argument(
        "--chunks-path",
        type=str,
        default="data/processed/legal_chunks.parquet",
        help="Path to legal_chunks.parquet",
    )
    parser.add_argument(
        "--lookup-path",
        type=str,
        default="data/processed/source_lookup.parquet",
        help="Path to source_lookup.parquet",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/indexes/bm25",
        help="Output directory to store serialized index",
    )
    parser.add_argument("--k1", type=float, default=1.5, help="BM25 k1 parameter")
    parser.add_argument("--b", type=float, default=0.75, help="BM25 b parameter")
    parser.add_argument("--sample", type=int, default=None, help="Index a sample of N chunks for testing")

    args = parser.parse_args()

    print("=" * 80)
    print("LAW LINGO — BM25 INDEX BUILDER")
    print("=" * 80)

    # 1. Validate input file paths
    if not os.path.exists(args.chunks_path):
        print(f"Error: Missing required chunks dataset: {args.chunks_path}", file=sys.stderr)
        sys.exit(1)
    if not os.path.exists(args.lookup_path):
        print(f"Error: Missing required source lookup dataset: {args.lookup_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading chunks from: {args.chunks_path}")
    df_chunks = pd.read_parquet(args.chunks_path)
    print(f"Total chunks loaded: {len(df_chunks):,}")

    print(f"Loading source lookup from: {args.lookup_path}")
    df_lookup = pd.read_parquet(args.lookup_path)
    print(f"Total canonical judgments loaded: {len(df_lookup):,}")

    if args.sample:
        print(f"Sampling {args.sample} chunks for quick build/test...")
        df_chunks = df_chunks.head(args.sample).copy()

    # 2. Build Index
    t_start = time.time()
    retriever = BM25Retriever.build(
        chunks_df=df_chunks,
        source_lookup_df=df_lookup,
        k1=args.k1,
        b=args.b,
        verbose=True,
    )
    build_duration = time.time() - t_start
    print(f"BM25 index built in {build_duration:.2f} seconds.")

    # 3. Save to disk
    print(f"Saving serialized index to: {args.output_dir}")
    retriever.save(args.output_dir)

    # 4. Measure index size
    total_size_bytes = 0
    for root, _, files in os.walk(args.output_dir):
        for f in files:
            fp = os.path.join(root, f)
            total_size_bytes += os.path.getsize(fp)
    size_mb = total_size_bytes / (1024 * 1024)

    print(f"Index artifact directory size: {size_mb:.2f} MB")
    print(f"Index build completed successfully in {build_duration:.2f}s.")
    print("=" * 80)


if __name__ == "__main__":
    main()
