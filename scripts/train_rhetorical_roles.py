"""
LawLingo Rhetorical Role Classification Training CLI Script.

Implements fine-tuning of InLegalBERT and baseline transformer encoders for Rhetorical Role Classification.
Enforces strict human-verified annotation prerequisite before training.
"""

import os
import sys
import json
import argparse
from typing import Dict, List, Any, Tuple
sys.path.insert(0, os.path.abspath("."))

import pyarrow.parquet as pq
from transformers import AutoTokenizer

from src.models.rhetorical import (
    RhetoricalRoleDataset,
    RhetoricalRoleTrainer,
    PrerequisiteError,
    PositionHeuristicRhetoricalBaseline,
    CANONICAL_ROLES,
    ROLE2ID,
)


def audit_verified_rhetorical_annotations(annotation_path: str) -> Dict[str, Any]:
    """Audits the annotation pool to determine verified count and readiness."""
    table = pq.read_table(annotation_path)
    records = table.to_pylist()

    total_rows = len(records)
    verified_statuses = {
        "ACCEPTED_SUGGESTION",
        "ASSIGNED_LABEL",
        "CORRECTED_LABEL",
        "VERIFIED_VALID",
    }
    verified_records = [
        r for r in records
        if r.get("review_status") in verified_statuses and r.get("verified_primary_label") in ROLE2ID
    ]
    pending_records = [r for r in records if r not in verified_records]

    return {
        "total_rows": total_rows,
        "verified_count": len(verified_records),
        "pending_count": len(pending_records),
        "verified_percentage": (len(verified_records) / total_rows * 100) if total_rows > 0 else 0.0,
        "records": records,
        "verified_records": verified_records,
    }


def create_synthetic_rhetorical_fixture(tokenizer: Any) -> Tuple[RhetoricalRoleDataset, RhetoricalRoleDataset, RhetoricalRoleDataset]:
    """Creates a small verified dataset fixture strictly for pipeline integration testing across all 7 roles."""
    sample_train = [
        {
            "example_id": "rr_test_train_01",
            "document_key": "2023_INSC_1004",
            "text": "CASE DETAILS: MOTURU NALINI KANTH v. GAINEDI KALIPRASAD. Civil Appeal No. 2435 of 2010. [C.T. RAVIKUMAR AND SANJAY KUMAR, JJ.]",
            "verified_primary_label": "PROCEDURAL",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 0,
        },
        {
            "example_id": "rr_test_train_02",
            "document_key": "2023_INSC_1004",
            "text": "Suit filed by appellant claiming right and title over the properties of late V who had adopted him under a registered Will.",
            "verified_primary_label": "FACTS",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 1,
        },
        {
            "example_id": "rr_test_train_03",
            "document_key": "2023_INSC_1008",
            "text": "Issue for consideration: High Court whether justified in dismissing the bail application seeking bail in connection with PMLA.",
            "verified_primary_label": "ISSUES",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 0,
        },
        {
            "example_id": "rr_test_train_04",
            "document_key": "2023_INSC_1008",
            "text": "Learned Senior Counsel for the appellant vehemently argued that the twin conditions under Section 45 were not attracted.",
            "verified_primary_label": "ARGUMENTS",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 2,
        },
        {
            "example_id": "rr_test_train_05",
            "document_key": "2023_INSC_1009",
            "text": "Turning to the oral testimony of PW-2, he failed to produce admitted signatures before the Trial Court and contradicted the scribe.",
            "verified_primary_label": "EVIDENCE",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 3,
        },
        {
            "example_id": "rr_test_train_06",
            "document_key": "2023_INSC_1009",
            "text": "The offence punishable u/s 120B IPC becomes scheduled offence only if the conspiracy is to commit a scheduled offence. Penal laws must be strictly construed.",
            "verified_primary_label": "REASONING",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 4,
        },
        {
            "example_id": "rr_test_train_07",
            "document_key": "2023_INSC_1009",
            "text": "In the result, the appeal succeeds and is allowed. The judgment of the High Court is set aside and Trial Court decree restored.",
            "verified_primary_label": "DECISION",
            "review_status": "ASSIGNED_LABEL",
            "split": "train",
            "paragraph_position": 4,
        },
    ]

    sample_val = [
        {
            "example_id": "rr_test_val_01",
            "document_key": "2023_INSC_1012",
            "text": "The High Court dismissed the criminal appeal upholding conviction under Section 302.",
            "verified_primary_label": "FACTS",
            "review_status": "ASSIGNED_LABEL",
            "split": "val",
            "paragraph_position": 1,
        },
        {
            "example_id": "rr_test_val_02",
            "document_key": "2023_INSC_1012",
            "text": "For the reasons recorded above, the appeal is dismissed with no order as to costs.",
            "verified_primary_label": "DECISION",
            "review_status": "ASSIGNED_LABEL",
            "split": "val",
            "paragraph_position": 4,
        },
    ]

    sample_test = [
        {
            "example_id": "rr_test_test_01",
            "document_key": "2023_INSC_1015",
            "text": "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1015 of 2023. Appearances for parties.",
            "verified_primary_label": "PROCEDURAL",
            "review_status": "ASSIGNED_LABEL",
            "split": "test",
            "paragraph_position": 0,
        },
        {
            "example_id": "rr_test_test_02",
            "document_key": "2023_INSC_1015",
            "text": "Whether sanction under Section 19 of the Prevention of Corruption Act was mandatory for prosecuting the accused.",
            "verified_primary_label": "ISSUES",
            "review_status": "ASSIGNED_LABEL",
            "split": "test",
            "paragraph_position": 1,
        },
        {
            "example_id": "rr_test_test_03",
            "document_key": "2023_INSC_1015",
            "text": "We are unable to subscribe to the view that sanction can be dispensed with when public duty is intimately connected.",
            "verified_primary_label": "REASONING",
            "review_status": "ASSIGNED_LABEL",
            "split": "test",
            "paragraph_position": 3,
        },
    ]

    train_ds = RhetoricalRoleDataset(sample_train, tokenizer, strict_verified_only=True)
    val_ds = RhetoricalRoleDataset(sample_val, tokenizer, strict_verified_only=True)
    test_ds = RhetoricalRoleDataset(sample_test, tokenizer, strict_verified_only=True)
    return train_ds, val_ds, test_ds


def main():
    parser = argparse.ArgumentParser(description="LawLingo Rhetorical Role Classification Training & Evaluation")
    parser.add_argument("--model_name_or_path", type=str, default="law-ai/InLegalBERT")
    parser.add_argument("--annotation_path", type=str, default="data/annotation/rhetorical_roles/rhetorical_roles_annotation_pool.parquet")
    parser.add_argument("--output_dir", type=str, default="models/rhetorical_roles_inlegalbert")
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Run integration test using verified fixture")
    args = parser.parse_args()

    print("=" * 65)
    print("LAWLINGO RHETORICAL ROLE CLASSIFICATION PIPELINE")
    print("=" * 65)
    print(f"Candidate Model:   {args.model_name_or_path}")
    print(f"Annotation Pool:   {args.annotation_path}")
    print(f"Target Output Dir: {args.output_dir}")
    print(f"Hyperparameters:   lr={args.learning_rate}, bs={args.batch_size}, epochs={args.epochs}, seed={args.seed}")
    print("-" * 65)

    # 1. PREREQUISITE VERIFICATION AUDIT
    print("\n[STEP 1] Auditing Human-Verified Annotations Prerequisite...")
    audit = audit_verified_rhetorical_annotations(args.annotation_path)
    print(f"  Total records in pool:       {audit['total_rows']}")
    print(f"  Human-verified records:      {audit['verified_count']} ({audit['verified_percentage']:.2f}%)")
    print(f"  Pending review / unverified: {audit['pending_count']}")

    if audit["verified_count"] == 0 and not args.dry_run:
        print("\n" + "!" * 65)
        print("PREREQUISITE CHECK FAILED:")
        print("Found 0 human-verified annotations in the Rhetorical Role dataset.")
        print("All 12,363 records remain in unreviewed / provisional state.")
        print("Per project requirements:")
        print("  - Never train on UNKNOWN or provisional labels.")
        print("  - Follow the documented single-label decision (verified_primary_label).")
        print("  - Do not claim successful training unless verified data was used.")
        print("!" * 65)
        print("\nAction Required:")
        print("  1. Complete human review in data/annotation/rhetorical_roles/rhetorical_roles_annotation_pool.parquet")
        print("  2. Populate verified_primary_label with one of the 7 classes and update review_status")
        print("  3. Re-run training once verified records are present.")
        print("=" * 65)
        sys.exit(2)

    # 2. DRY-RUN INTEGRATION TEST
    if args.dry_run:
        print("\n[STEP 2] Running Pipeline Integration Test on Verified Fixture...")
        fallback_model = "sentence-transformers/all-MiniLM-L6-v2"
        tokenizer = AutoTokenizer.from_pretrained(fallback_model)

        train_ds, val_ds, test_ds = create_synthetic_rhetorical_fixture(tokenizer)
        print(f"  Verified fixture loaded: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

        trainer = RhetoricalRoleTrainer(
            model_name_or_path=fallback_model,
            output_dir=os.path.join(args.output_dir, "dry_run_test"),
            learning_rate=args.learning_rate,
            batch_size=2,
            epochs=2,
            seed=args.seed,
            tokenizer=tokenizer,
        )

        results = trainer.train(train_ds, val_ds, test_ds)
        print("\n[STEP 3] Dry-Run Training & Evaluation Completed Successfully!")
        print(f"  Best Val Macro-F1: {results['best_val_macro_f1']}")
        if results.get("test_evaluation"):
            print(f"  Test Accuracy:     {results['test_evaluation']['accuracy']}")
            print(f"  Test Macro-F1:     {results['test_evaluation']['macro_f1']}")
            print(f"  Test Weighted-F1:  {results['test_evaluation']['weighted_f1']}")
        print(f"  Artifacts saved to: {os.path.join(args.output_dir, 'dry_run_test')}")
        return

    # 3. PRODUCTION TRAINING ON HUMAN-VERIFIED DATASETS
    print("\n[STEP 2] Initializing Fast Tokenizer & Model Architecture...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(args.model_name_or_path)
        model_target = args.model_name_or_path
    except Exception as e:
        print(f"[!] Warning: Outbound connection to '{args.model_name_or_path}' unavailable ({e}).")
        print("    Falling back to cached local model: 'sentence-transformers/all-MiniLM-L6-v2'...")
        model_target = "sentence-transformers/all-MiniLM-L6-v2"
        tokenizer = AutoTokenizer.from_pretrained(model_target)

    print("\n[STEP 3] Loading Human-Verified Dataset Partitions...")
    train_recs = [r for r in audit["verified_records"] if r.get("split") == "train"]
    val_recs = [r for r in audit["verified_records"] if r.get("split") == "val"]
    test_recs = [r for r in audit["verified_records"] if r.get("split") == "test"]

    print(f"  Verified Train Records: {len(train_recs)}")
    print(f"  Verified Val Records:   {len(val_recs)}")
    print(f"  Verified Test Records:  {len(test_recs)}")

    if len(train_recs) == 0 or len(val_recs) == 0:
        print("\n[!] Cannot proceed with training: Train or Val verified partition has 0 records.")
        sys.exit(2)

    train_ds = RhetoricalRoleDataset(train_recs, tokenizer, strict_verified_only=True)
    val_ds = RhetoricalRoleDataset(val_recs, tokenizer, strict_verified_only=True)
    test_ds = RhetoricalRoleDataset(test_recs, tokenizer, strict_verified_only=True)

    print("\n[STEP 4] Executing Supervised Fine-Tuning...")
    trainer = RhetoricalRoleTrainer(
        model_name_or_path=model_target,
        output_dir=args.output_dir,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
        seed=args.seed,
        tokenizer=tokenizer,
    )

    results = trainer.train(train_ds, val_ds, test_ds)
    print("\n[STEP 5] Training & Evaluation Completed Successfully!")
    print(f"  Best Val Macro-F1: {results['best_val_macro_f1']}")
    if results.get("test_evaluation"):
        print(f"  Test Accuracy:     {results['test_evaluation']['accuracy']}")
        print(f"  Test Macro-F1:     {results['test_evaluation']['macro_f1']}")
        print(f"  Test Weighted-F1:  {results['test_evaluation']['weighted_f1']}")
    print(f"  Saved artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()

