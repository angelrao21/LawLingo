from pathlib import Path
import pandas as pd

files = [
    "data/training/similarity_pairs.parquet",
    "data/training/document_splits.parquet",
    "data/processed/source_lookup.parquet",
]

for filename in files:
    path = Path(filename)
    print("\n" + "=" * 70)
    print("FILE:", filename)

    if not path.exists():
        print("NOT FOUND")
        continue

    df = pd.read_parquet(path)
    print("Rows:", len(df))
    print("Columns:", df.columns.tolist())

    if "annotation_status" in df.columns:
        print("\nAnnotation status:")
        print(df["annotation_status"].value_counts(dropna=False))

    if "relevance_label" in df.columns:
        print("\nRelevance labels:")
        print(df["relevance_label"].value_counts(dropna=False))

    if "split" in df.columns:
        print("\nData splits:")
        print(df["split"].value_counts(dropna=False))

    print("\nSample rows:")
    print(df.head(3).to_string(index=False, max_colwidth=100))
