"""
LawLingo Annotation Adjudication Tool.

Merges independent annotations from two annotators for gold evaluation tasks:
- Automatically resolves unanimous agreements into verified status.
- Flags disputes and disagreements for lead reviewer/adjudicator attention.
- Ingests human adjudication resolutions.
- Exports updated double-annotation Parquet and verified evaluation datasets.

Usage:
    python3 scripts/adjudicate_annotations.py --task rr --ann1 <path> --ann2 <path> [--resolutions <res.json>] --output_gold <parquet>
    python3 scripts/adjudicate_annotations.py --task ner --ann1 <path> --ann2 <path> [--resolutions <res.json>] --output_gold <parquet>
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
from src.annotation.adjudication import (
    merge_and_adjudicate_rr_gold,
    merge_and_adjudicate_ner_gold,
    filter_verified_gold_dataset,
)


def run_rr_adjudication(ann1_path: str, ann2_path: str, res_path: str, out_gold_path: str, out_verified_path: str = None):
    ann1_records = parse_label_studio_rr_export(ann1_path)
    ann2_records = parse_label_studio_rr_export(ann2_path)

    resolutions = {}
    if res_path and os.path.exists(res_path):
        with open(res_path, "r", encoding="utf-8") as f:
            resolutions = json.load(f)
        print(f"[+] Loaded {len(resolutions)} adjudication resolutions from {res_path}")

    merged, summary = merge_and_adjudicate_rr_gold(ann1_records, ann2_records, resolutions)

    print("=" * 65)
    print("RHETORICAL ROLE ADJUDICATION SUMMARY")
    print("=" * 65)
    print(f"Total Gold Tasks:         {summary['total_gold_tasks']}")
    print(f"Both Annotated Tasks:     {summary['both_annotated_tasks']}")
    print(f"Unanimous Agreements:     {summary['unanimous_agreements']}")
    print(f"Disagreements Flagged:    {summary['disagreements']}")
    print(f"Adjudicated Resolved:     {summary['adjudicated_resolved']}")
    print(f"Pending Adjudication:     {summary['pending_adjudication']}")
    print(f"Verified-Ready Count:     {summary['verified_ready_count']}")
    print(f"Observed Agreement (Po):  {summary['agreement_metrics']['observed_agreement']:.4f}")
    print(f"Cohen's Kappa (kappa):    {summary['agreement_metrics']['cohen_kappa']:.4f}")
    print("=" * 65)

    # Save merged gold table
    if out_gold_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_gold_path)), exist_ok=True)
        table = pa.Table.from_pylist(merged)
        pq.write_table(table, out_gold_path)
        print(f"[+] Exported updated gold table ({len(merged)} rows) to: {out_gold_path}")

    # Optionally export verified-only evaluation dataset
    if out_verified_path:
        verified = filter_verified_gold_dataset(merged)
        os.makedirs(os.path.dirname(os.path.abspath(out_verified_path)), exist_ok=True)
        v_table = pa.Table.from_pylist(verified)
        pq.write_table(v_table, out_verified_path)
        print(f"[+] Exported verified-only evaluation set ({len(verified)} rows) to: {out_verified_path}")

    return summary


def run_ner_adjudication(ann1_path: str, ann2_path: str, res_path: str, out_gold_path: str, out_verified_path: str = None):
    ann1_records = parse_label_studio_ner_export(ann1_path)
    ann2_records = parse_label_studio_ner_export(ann2_path)

    resolutions = {}
    if res_path and os.path.exists(res_path):
        with open(res_path, "r", encoding="utf-8") as f:
            resolutions = json.load(f)
        print(f"[+] Loaded {len(resolutions)} adjudication resolutions from {res_path}")

    merged, summary = merge_and_adjudicate_ner_gold(ann1_records, ann2_records, resolutions)

    print("=" * 65)
    print("LEGAL NER ADJUDICATION SUMMARY")
    print("=" * 65)
    print(f"Total Gold Tasks:         {summary['total_gold_tasks']}")
    print(f"Both Annotated Tasks:     {summary['both_annotated_tasks']}")
    print(f"Unanimous Agreements:     {summary['unanimous_agreements']}")
    print(f"Disagreements Flagged:    {summary['disagreements']}")
    print(f"Adjudicated Resolved:     {summary['adjudicated_resolved']}")
    print(f"Pending Adjudication:     {summary['pending_adjudication']}")
    print(f"Verified-Ready Count:     {summary['verified_ready_count']}")
    print(f"Exact Span F1:            {summary['span_agreement_metrics']['exact_f1']:.4f}")
    print("=" * 65)

    if out_gold_path:
        os.makedirs(os.path.dirname(os.path.abspath(out_gold_path)), exist_ok=True)
        table = pa.Table.from_pylist(merged)
        pq.write_table(table, out_gold_path)
        print(f"[+] Exported updated gold table ({len(merged)} rows) to: {out_gold_path}")

    if out_verified_path:
        verified = filter_verified_gold_dataset(merged)
        os.makedirs(os.path.dirname(os.path.abspath(out_verified_path)), exist_ok=True)
        v_table = pa.Table.from_pylist(verified)
        pq.write_table(v_table, out_verified_path)
        print(f"[+] Exported verified-only evaluation set ({len(verified)} rows) to: {out_verified_path}")

    return summary


def main():
    parser = argparse.ArgumentParser(description="Adjudicate double-annotated gold datasets.")
    parser.add_argument("--task", required=True, choices=["ner", "rr"], help="Annotation task")
    parser.add_argument("--ann1", required=True, help="Annotator 1 export JSON")
    parser.add_argument("--ann2", required=True, help="Annotator 2 export JSON")
    parser.add_argument("--resolutions", default=None, help="Optional adjudicator resolutions JSON")
    parser.add_argument("--output_gold", default=None, help="Output Parquet path for merged gold tasks")
    parser.add_argument("--output_verified", default=None, help="Output Parquet path for verified-only tasks")
    args = parser.parse_args()

    if args.task == "rr":
        run_rr_adjudication(args.ann1, args.ann2, args.resolutions, args.output_gold, args.output_verified)
    else:
        run_ner_adjudication(args.ann1, args.ann2, args.resolutions, args.output_gold, args.output_verified)


if __name__ == "__main__":
    main()

