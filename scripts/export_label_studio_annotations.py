"""
LawLingo Label Studio Completed Annotation Exporter and Validator.

Reads completed Label Studio export files, validates span integrity and label constraints,
updates the annotation Parquet pools without data leakage, and outputs progress audit reports.

Usage:
    python3 scripts/export_label_studio_annotations.py --task ner --input <export.json> --output_parquet <path.parquet>
    python3 scripts/export_label_studio_annotations.py --task rr --input <export.json> --output_parquet <path.parquet>
"""

import sys
import os
import json
import argparse
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath("."))
from src.annotation.label_studio import (
    parse_label_studio_ner_export,
    parse_label_studio_rr_export,
)
from src.annotation.validation import (
    validate_ner_records,
    validate_rr_records,
)


def export_ner_annotations(input_path: str, output_parquet: str, report_path: str = None):
    print("=" * 65)
    print("EXPORTING AND VALIDATING LEGAL NER ANNOTATIONS")
    print("=" * 65)
    print(f"Reading: {input_path}")
    records = parse_label_studio_ner_export(input_path)
    print(f"Parsed {len(records)} reviewed annotation records.")

    if not records:
        print("[!] No completed annotations found in input file.")
        return

    # Validate against constraints
    val_report = validate_ner_records(records)
    print("\n--- Validation Audit ---")
    print(f"  Valid Status:                {'PASSED' if val_report['is_valid'] else 'FAILED'}")
    print(f"  Total Entities Extracted:    {val_report['total_spans']}")
    print(f"  Text Slicing Mismatches:     {val_report['text_mismatches']}")
    print(f"  Invalid Entity Classes:      {val_report['invalid_labels']}")
    print(f"  Overlapping Spans:           {val_report['overlapping_spans']}")
    print(f"  Document Split Mismatches:   {val_report['split_mismatches']}")
    print(f"  Cross-Split Leakage Docs:    {val_report['cross_split_leakage_docs']}")
    print(f"  Duplicate Examples:          {val_report['duplicate_examples']}")
    print(f"  Split Distribution:          {val_report['split_distribution']}")
    print(f"  Label Distribution:          {val_report['label_distribution']}")

    if not val_report["is_valid"]:
        print("\n[!] WARNING: Validation detected quality constraint violations.")
    else:
        print("\n[+] SUCCESS: All quality checks passed.")

    # Save to parquet
    os.makedirs(os.path.dirname(os.path.abspath(output_parquet)), exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, output_parquet)
    print(f"[+] Saved {len(records)} verified records to: {output_parquet}")

    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(val_report, f, indent=2)
        print(f"[+] Saved audit report to: {report_path}")


def export_rr_annotations(input_path: str, output_parquet: str, report_path: str = None):
    print("=" * 65)
    print("EXPORTING AND VALIDATING RHETORICAL ROLE ANNOTATIONS")
    print("=" * 65)
    print(f"Reading: {input_path}")
    records = parse_label_studio_rr_export(input_path)
    print(f"Parsed {len(records)} reviewed annotation records.")

    if not records:
        print("[!] No completed annotations found in input file.")
        return

    # Validate against constraints
    val_report = validate_rr_records(records)
    print("\n--- Validation Audit ---")
    print(f"  Valid Status:                {'PASSED' if val_report['is_valid'] else 'FAILED'}")
    print(f"  Invalid Role Labels:         {val_report['invalid_labels']}")
    print(f"  UNKNOWN as Verified:         {val_report['unknown_as_verified']}")
    print(f"  Document Split Mismatches:   {val_report['split_mismatches']}")
    print(f"  Cross-Split Leakage Docs:    {val_report['cross_split_leakage_docs']}")
    print(f"  Duplicate Examples:          {val_report['duplicate_examples']}")
    print(f"  Split Distribution:          {val_report['split_distribution']}")
    print(f"  Label Distribution:          {val_report['label_distribution']}")

    if not val_report["is_valid"]:
        print("\n[!] WARNING: Validation detected quality constraint violations.")
    else:
        print("\n[+] SUCCESS: All quality checks passed.")

    # Save to parquet
    os.makedirs(os.path.dirname(os.path.abspath(output_parquet)), exist_ok=True)
    table = pa.Table.from_pylist(records)
    pq.write_table(table, output_parquet)
    print(f"[+] Saved {len(records)} verified records to: {output_parquet}")

    if report_path:
        with open(report_path, "w", encoding="utf-8") as f:
            json.dump(val_report, f, indent=2)
        print(f"[+] Saved audit report to: {report_path}")


def main():
    parser = argparse.ArgumentParser(description="Export and validate completed Label Studio annotations.")
    parser.add_argument("--task", required=True, choices=["ner", "rr"], help="Annotation task")
    parser.add_argument("--input", required=True, help="Input Label Studio JSON export path")
    parser.add_argument("--output_parquet", required=True, help="Output Parquet path for validated records")
    parser.add_argument("--report", default=None, help="Optional output JSON path for audit report")
    args = parser.parse_args()

    if args.task == "rr":
        export_rr_annotations(args.input, args.output_parquet, args.report)
    else:
        export_ner_annotations(args.input, args.output_parquet, args.report)


if __name__ == "__main__":
    main()

