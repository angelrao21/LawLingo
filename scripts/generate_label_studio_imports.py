"""
LawLingo Label Studio Import Generator.

Reads LawLingo Parquet annotation tasks and exports import-ready JSON files for Label Studio,
including pre-annotation suggestions, exact character offsets, and double-annotator assignments.

Usage:
    python3 scripts/generate_label_studio_imports.py
"""

import os
import sys
import argparse

sys.path.insert(0, os.path.abspath("."))
from src.annotation.label_studio import parquet_to_label_studio_ner, parquet_to_label_studio_rr


def main():
    parser = argparse.ArgumentParser(description="Generate Label Studio import files.")
    parser.add_argument("--output_base_dir", default="data/annotation/label_studio", help="Output directory")
    args = parser.parse_args()

    ner_out_dir = os.path.join(args.output_base_dir, "ner")
    rr_out_dir = os.path.join(args.output_base_dir, "rhetorical_roles")
    os.makedirs(ner_out_dir, exist_ok=True)
    os.makedirs(rr_out_dir, exist_ok=True)

    print("=" * 65)
    print("GENERATING LABEL STUDIO IMPORT-READY DATASETS")
    print("=" * 65)

    # 1. LEGAL NER EXPORTS
    print("\n--- 1. Generating LegalNER Import Files ---")

    # Double Annotation Gold Evaluation Set (500 tasks)
    gold_ner_parquet = "data/annotation/ner/ner_gold_test_double_annotation.parquet"
    if os.path.exists(gold_ner_parquet):
        # Annotator 1 package
        n1 = parquet_to_label_studio_ner(
            gold_ner_parquet,
            os.path.join(ner_out_dir, "ner_gold_annotator_1_import.json"),
            include_predictions=True,
            annotator_target="annotator_1",
        )
        print(f"  [+] Created ner_gold_annotator_1_import.json: {n1} tasks")

        # Annotator 2 package (independent)
        n2 = parquet_to_label_studio_ner(
            gold_ner_parquet,
            os.path.join(ner_out_dir, "ner_gold_annotator_2_import.json"),
            include_predictions=True,
            annotator_target="annotator_2",
        )
        print(f"  [+] Created ner_gold_annotator_2_import.json: {n2} tasks")

    # Single-annotator split task files
    splits = [
        ("ner_train_tasks.parquet", "ner_train_tasks_import.json"),
        ("ner_val_tasks.parquet", "ner_val_tasks_import.json"),
        ("ner_test_tasks.parquet", "ner_test_tasks_import.json"),
    ]
    for p_file, out_json in splits:
        p_path = os.path.join("data/annotation/ner", p_file)
        if os.path.exists(p_path):
            n = parquet_to_label_studio_ner(
                p_path,
                os.path.join(ner_out_dir, out_json),
                include_predictions=True,
            )
            print(f"  [+] Created {out_json}: {n} tasks")

    # 2. RHETORICAL ROLE EXPORTS
    print("\n--- 2. Generating Rhetorical Role Import Files ---")

    # Double Annotation Gold Evaluation Set (600 tasks)
    gold_rr_parquet = "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet"
    if os.path.exists(gold_rr_parquet):
        r1 = parquet_to_label_studio_rr(
            gold_rr_parquet,
            os.path.join(rr_out_dir, "rr_gold_annotator_1_import.json"),
            include_predictions=True,
            annotator_target="annotator_1",
        )
        print(f"  [+] Created rr_gold_annotator_1_import.json: {r1} tasks")

        r2 = parquet_to_label_studio_rr(
            gold_rr_parquet,
            os.path.join(rr_out_dir, "rr_gold_annotator_2_import.json"),
            include_predictions=True,
            annotator_target="annotator_2",
        )
        print(f"  [+] Created rr_gold_annotator_2_import.json: {r2} tasks")

    # Single-annotator split task files
    rr_splits = [
        ("rr_train_tasks.parquet", "rr_train_tasks_import.json"),
        ("rr_val_tasks.parquet", "rr_val_tasks_import.json"),
        ("rr_test_tasks.parquet", "rr_test_tasks_import.json"),
    ]
    for p_file, out_json in rr_splits:
        p_path = os.path.join("data/annotation/rhetorical_roles", p_file)
        if os.path.exists(p_path):
            n = parquet_to_label_studio_rr(
                p_path,
                os.path.join(rr_out_dir, out_json),
                include_predictions=True,
            )
            print(f"  [+] Created {out_json}: {n} tasks")

    print("\n" + "=" * 65)
    print("ALL IMPORT FILES GENERATED SUCCESSFULLY")
    print(f"Location: {args.output_base_dir}/")
    print("=" * 65)


if __name__ == "__main__":
    main()

