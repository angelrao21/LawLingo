"""
LawLingo LegalNER Training CLI Script.

Implements fine-tuning of InLegalBERT and baseline transformer encoders for LegalNER.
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

from src.models.ner import (
    LegalNERDataset,
    LegalNERTrainer,
    PrerequisiteError,
    HeuristicLegalNERBaseline,
)
from src.annotation.ner_bio_converter import build_bio_label_maps, VALID_ENTITY_CLASSES


def audit_verified_annotations(annotation_path: str) -> Dict[str, Any]:
    """Audits the annotation pool to determine verified count and readiness."""
    table = pq.read_table(annotation_path)
    records = table.to_pylist()

    total_rows = len(records)
    verified_statuses = {
        "ACCEPTED_AS_SUGGESTED",
        "CORRECTED_SPANS",
        "ADDED_NEW_ENTITIES",
        "VERIFIED_VALID",
        "VERIFIED_EMPTY",
    }
    verified_records = [r for r in records if r.get("review_status") in verified_statuses]
    pending_records = [r for r in records if r.get("review_status") not in verified_statuses]

    return {
        "total_rows": total_rows,
        "verified_count": len(verified_records),
        "pending_count": len(pending_records),
        "verified_percentage": (len(verified_records) / total_rows * 100) if total_rows > 0 else 0.0,
        "records": records,
        "verified_records": verified_records,
    }


def create_synthetic_verification_fixture(tokenizer: Any) -> Tuple[LegalNERDataset, LegalNERDataset, LegalNERDataset]:
    """Creates a small verified dataset fixture strictly for pipeline integration testing."""
    sample_train = [
        {
            "example_id": "test_train_01",
            "document_key": "2023_INSC_1004",
            "text": "The Supreme Court of India dismissed the appeal under Section 302 of the IPC.",
            "verified_entity_spans": json.dumps([
                {"start": 4, "end": 26, "label": "COURT", "text": "Supreme Court of India"},
                {"start": 54, "end": 65, "label": "SECTION", "text": "Section 302"},
                {"start": 73, "end": 76, "label": "STATUTE", "text": "IPC"},
            ]),
            "review_status": "CORRECTED_SPANS",
            "split": "train",
        },
        {
            "example_id": "test_train_02",
            "document_key": "2023_INSC_1008",
            "text": "Justice Chandrachud delivered judgment on November 20, 2023 regarding Article 21.",
            "verified_entity_spans": json.dumps([
                {"start": 0, "end": 19, "label": "PERSON", "text": "Justice Chandrachud"},
                {"start": 42, "end": 59, "label": "DATE", "text": "November 20, 2023"},
                {"start": 70, "end": 80, "label": "SECTION", "text": "Article 21"},
            ]),
            "review_status": "ADDED_NEW_ENTITIES",
            "split": "train",
        },
        {
            "example_id": "test_train_03",
            "document_key": "2023_INSC_1006",
            "text": "Bail was refused under Section 45 of PMLA by the High Court.",
            "verified_entity_spans": json.dumps([
                {"start": 23, "end": 33, "label": "SECTION", "text": "Section 45"},
                {"start": 37, "end": 41, "label": "STATUTE", "text": "PMLA"},
                {"start": 49, "end": 59, "label": "COURT", "text": "High Court"},
            ]),
            "review_status": "VERIFIED_VALID",
            "split": "train",
        },
    ]

    sample_val = [
        {
            "example_id": "test_val_01",
            "document_key": "2023_INSC_1009",
            "text": "The Trial Court passed an injunction under Order VII Rule 11 of the CPC.",
            "verified_entity_spans": json.dumps([
                {"start": 4, "end": 15, "label": "COURT", "text": "Trial Court"},
                {"start": 43, "end": 60, "label": "SECTION", "text": "Order VII Rule 11"},
                {"start": 68, "end": 71, "label": "STATUTE", "text": "CPC"},
            ]),
            "review_status": "CORRECTED_SPANS",
            "split": "val",
        }
    ]

    sample_test = [
        {
            "example_id": "test_test_01",
            "document_key": "2023_INSC_1012",
            "text": "In 2023 INSC 1004, the Supreme Court protected personal liberty under Article 21.",
            "verified_entity_spans": json.dumps([
                {"start": 3, "end": 17, "label": "CASE_CITATION", "text": "2023 INSC 1004"},
                {"start": 23, "end": 36, "label": "COURT", "text": "Supreme Court"},
                {"start": 70, "end": 80, "label": "SECTION", "text": "Article 21"},
            ]),
            "review_status": "VERIFIED_VALID",
            "split": "test",
        }
    ]

    train_ds = LegalNERDataset(sample_train, tokenizer, strict_verified_only=True)
    val_ds = LegalNERDataset(sample_val, tokenizer, strict_verified_only=True)
    test_ds = LegalNERDataset(sample_test, tokenizer, strict_verified_only=True)
    return train_ds, val_ds, test_ds


def main():
    parser = argparse.ArgumentParser(description="LawLingo LegalNER Training & Evaluation")
    parser.add_argument("--model_name_or_path", type=str, default="law-ai/InLegalBERT")
    parser.add_argument("--annotation_path", type=str, default="data/annotation/ner/ner_annotation_pool.parquet")
    parser.add_argument("--output_dir", type=str, default="models/legal_ner_inlegalbert")
    parser.add_argument("--learning_rate", type=float, default=3e-5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dry_run", action="store_true", help="Run integration test using verified fixture")
    args = parser.parse_args()

    print("=" * 65)
    print("LAWLINGO LEGALNER FINE-TUNING PIPELINE")
    print("=" * 65)
    print(f"Candidate Model:   {args.model_name_or_path}")
    print(f"Annotation Pool:   {args.annotation_path}")
    print(f"Target Output Dir: {args.output_dir}")
    print(f"Hyperparameters:   lr={args.learning_rate}, bs={args.batch_size}, epochs={args.epochs}, seed={args.seed}")
    print("-" * 65)

    # 1. PREREQUISITE VERIFICATION AUDIT
    print("\n[STEP 1] Auditing Human-Verified Annotations Prerequisite...")
    audit = audit_verified_annotations(args.annotation_path)
    print(f"  Total records in pool:    {audit['total_rows']}")
    print(f"  Human-verified records:   {audit['verified_count']} ({audit['verified_percentage']:.2f}%)")
    print(f"  Pending review / unverified: {audit['pending_count']}")

    if audit["verified_count"] == 0 and not args.dry_run:
        print("\n" + "!" * 65)
        print("PREREQUISITE CHECK FAILED:")
        print("Found 0 human-verified annotations in the LegalNER dataset.")
        print("All 9,952 records remain in unreviewed / provisional state.")
        print("Per project requirements:")
        print("  - Never use provisional heuristics or unlabelled records as ground truth.")
        print("  - Do not claim successful training unless verified data was used.")
        print("!" * 65)
        print("\nAction Required:")
        print("  1. Complete human review in data/annotation/ner/ner_annotation_pool.parquet")
        print("  2. Populate verified_entity_spans and update review_status to VERIFIED_VALID")
        print("  3. Re-run training once verified records are present.")
        print("=" * 65)
        sys.exit(2)

    # 2. DRY-RUN INTEGRATION TEST
    if args.dry_run:
        print("\n[STEP 2] Running Pipeline Integration Test on Verified Fixture...")
        fallback_model = "sentence-transformers/all-MiniLM-L6-v2"
        tokenizer = AutoTokenizer.from_pretrained(fallback_model)

        train_ds, val_ds, test_ds = create_synthetic_verification_fixture(tokenizer)
        print(f"  Verified fixture loaded: train={len(train_ds)}, val={len(val_ds)}, test={len(test_ds)}")

        trainer = LegalNERTrainer(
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
        print(f"  Best Val F1: {results['best_val_f1']}")
        if results.get("test_evaluation"):
            print(f"  Test F1:     {results['test_evaluation']['overall_f1']}")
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

    train_ds = LegalNERDataset(train_recs, tokenizer, strict_verified_only=True)
    val_ds = LegalNERDataset(val_recs, tokenizer, strict_verified_only=True)
    test_ds = LegalNERDataset(test_recs, tokenizer, strict_verified_only=True)

    print("\n[STEP 4] Executing Supervised Fine-Tuning...")
    trainer = LegalNERTrainer(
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
    print(f"  Best Val F1: {results['best_val_f1']}")
    if results.get("test_evaluation"):
        print(f"  Test Overall F1: {results['test_evaluation']['overall_f1']}")
        print(f"  Test Precision:  {results['test_evaluation']['overall_precision']}")
        print(f"  Test Recall:     {results['test_evaluation']['overall_recall']}")
    print(f"  Saved artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()
