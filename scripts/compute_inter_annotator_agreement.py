"""
LawLingo Inter-Annotator Agreement (IAA) CLI.

Computes agreement metrics between two independent annotators on the gold evaluation subsets:
- Rhetorical Roles: Observed Agreement, Expected Chance Agreement, Cohen's Kappa, Confusion Matrix.
- LegalNER: Exact Span Match Precision/Recall/F1, Lenient Span Overlap F1, Per-Entity-Class Breakdown.

Usage:
    python3 scripts/compute_inter_annotator_agreement.py --task rr --ann1 <path> --ann2 <path> [--output <report.json>]
    python3 scripts/compute_inter_annotator_agreement.py --task ner --ann1 <path> --ann2 <path> [--output <report.json>]
"""

import sys
import os
import json
import argparse

sys.path.insert(0, os.path.abspath("."))
from src.annotation.label_studio import (
    parse_label_studio_ner_export,
    parse_label_studio_rr_export,
)
from src.annotation.agreement import (
    compute_rhetorical_role_agreement,
    compute_ner_span_agreement,
    compute_ner_character_kappa,
)


def run_rr_agreement(ann1_path: str, ann2_path: str, output_path: str = None):
    ann1_records = parse_label_studio_rr_export(ann1_path)
    ann2_records = parse_label_studio_rr_export(ann2_path)

    ann2_dict = {r["example_id"]: r["verified_primary_label"] for r in ann2_records}

    paired_1 = []
    paired_2 = []

    for r in ann1_records:
        ex_id = r["example_id"]
        if ex_id in ann2_dict:
            paired_1.append(r["verified_primary_label"])
            paired_2.append(ann2_dict[ex_id])

    metrics = compute_rhetorical_role_agreement(paired_1, paired_2)

    print("=" * 65)
    print("RHETORICAL ROLE INTER-ANNOTATOR AGREEMENT REPORT")
    print("=" * 65)
    print(f"Total Paired Tasks:        {metrics['total_items']}")
    print(f"Unanimous Agreed Count:    {metrics['agreed_count']}")
    print(f"Disagreements Count:       {metrics['disagreements_count']}")
    print(f"Observed Agreement (Po):   {metrics['observed_agreement']:.4f} ({metrics['observed_agreement']*100:.2f}%)")
    print(f"Chance Agreement (Pe):     {metrics['expected_chance_agreement']:.4f}")
    print(f"Cohen's Kappa (kappa):     {metrics['cohen_kappa']:.4f}")
    print("-" * 65)
    print("PER-CLASS F1 AGREEMENT:")
    for role, stats in metrics["per_class"].items():
        print(f"  {role:12s} | Agreed: {stats['agreed_count']:3d} | Ann1: {stats['annotator_1_count']:3d} | Ann2: {stats['annotator_2_count']:3d} | F1: {stats['f1_agreement']:.4f}")
    print("=" * 65)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[+] Saved metrics report to: {output_path}")

    return metrics


def run_ner_agreement(ann1_path: str, ann2_path: str, output_path: str = None):
    ann1_records = parse_label_studio_ner_export(ann1_path)
    ann2_records = parse_label_studio_ner_export(ann2_path)

    ann2_dict = {r["example_id"]: (r["verified_entity_spans"], r.get("text", "")) for r in ann2_records}

    paired_spans_1 = []
    paired_spans_2 = []
    paired_texts = []

    for r in ann1_records:
        ex_id = r["example_id"]
        if ex_id in ann2_dict:
            paired_spans_1.append(r["verified_entity_spans"])
            s2, text = ann2_dict[ex_id]
            paired_spans_2.append(s2)
            paired_texts.append(text or r.get("text", ""))

    metrics = compute_ner_span_agreement(paired_spans_1, paired_spans_2)
    char_kappa = compute_ner_character_kappa(paired_texts, paired_spans_1, paired_spans_2)
    metrics["character_level_cohen_kappa"] = round(char_kappa, 4)

    print("=" * 65)
    print("LEGAL NER INTER-ANNOTATOR AGREEMENT REPORT")
    print("=" * 65)
    print(f"Total Paired Tasks:         {len(paired_spans_1)}")
    print(f"Annotator 1 Total Spans:    {metrics['total_annotator_1_spans']}")
    print(f"Annotator 2 Total Spans:    {metrics['total_annotator_2_spans']}")
    print(f"Exact Matches:              {metrics['exact_matches']}")
    print(f"Exact Precision:            {metrics['exact_precision']:.4f}")
    print(f"Exact Recall:               {metrics['exact_recall']:.4f}")
    print(f"Exact Span F1:              {metrics['exact_f1']:.4f}")
    print(f"Lenient Overlap F1:         {metrics['lenient_f1']:.4f}")
    print(f"Character-level Cohen's k:  {char_kappa:.4f}")
    print("-" * 65)
    print("PER-ENTITY-CLASS EXACT F1 AGREEMENT:")
    for ent, stats in metrics["per_class"].items():
        print(f"  {ent:14s} | Matches: {stats['exact_matches']:3d} | Ann1: {stats['annotator_1_spans']:3d} | Ann2: {stats['annotator_2_spans']:3d} | F1: {stats['f1']:.4f}")
    print("=" * 65)

    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)
        print(f"[+] Saved metrics report to: {output_path}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Calculate Inter-Annotator Agreement (IAA).")
    parser.add_argument("--task", required=True, choices=["ner", "rr"], help="Annotation task")
    parser.add_argument("--ann1", required=True, help="Path to Annotator 1 Label Studio JSON export")
    parser.add_argument("--ann2", required=True, help="Path to Annotator 2 Label Studio JSON export")
    parser.add_argument("--output", default=None, help="Optional output JSON path for metrics")
    args = parser.parse_args()

    if args.task == "rr":
        run_rr_agreement(args.ann1, args.ann2, args.output)
    else:
        run_ner_agreement(args.ann1, args.ann2, args.output)


if __name__ == "__main__":
    main()

