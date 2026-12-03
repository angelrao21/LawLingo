"""
LawLingo Phase 2 Genuine Fine-Tuning Script for InLegalBERT (LegalNER & Rhetorical Roles).

Trains law-ai/InLegalBERT on the verified LegalEval (SemEval 2023 Task 6) datasets:
- LegalNER: 8,041 train / 1,394 val / 949 test paragraphs (8 canonical entity classes, BIO scheme)
- Rhetorical Roles: 25,418 train / 3,568 val / 2,890 test sentences (canonical roles)

Supports CUDA (with AMP fp16), Apple Silicon MPS, and CPU.
Logs epoch-level train_loss, val_loss, val_f1, saves best_tuned_checkpoint,
and outputs test evaluation metrics + confusion matrices.

Usage:
    python3 scripts/train_inlegalbert_phase2.py --task ner --epochs 3 --batch_size 16
    python3 scripts/train_inlegalbert_phase2.py --task rr --epochs 3 --batch_size 16
    python3 scripts/train_inlegalbert_phase2.py --task both --epochs 3 --max_train_samples 2000
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional

import pyarrow.parquet as pq
import torch
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath("."))
from src.models.ner.dataset import LegalNERDataset
from src.models.ner.trainer import LegalNERTrainer
from src.models.rhetorical.dataset import RhetoricalRoleDataset
from src.models.rhetorical.trainer import RhetoricalRoleTrainer


def load_parquet_records(path: str, max_samples: Optional[int] = None) -> List[Dict[str, Any]]:
    records = pq.read_table(path).to_pylist()
    if max_samples is not None and max_samples > 0:
        records = records[:max_samples]
    return records


def run_ner_training(args):
    print("=" * 75)
    print(f"FINE-TUNING {args.model_name} FOR LEGAL NER")
    print("=" * 75)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_recs = load_parquet_records("data/training/verified/ner_train_verified.parquet", args.max_train_samples)
    val_recs = load_parquet_records("data/training/verified/ner_val_verified.parquet", args.max_val_samples)
    test_recs = load_parquet_records("data/training/verified/ner_test_verified.parquet", args.max_test_samples)

    print(f"Loaded NER splits -> Train: {len(train_recs)}, Val: {len(val_recs)}, Test: {len(test_recs)}")

    train_ds = LegalNERDataset(train_recs, tokenizer=tokenizer, max_length=args.max_length, strict_verified_only=True)
    val_ds = LegalNERDataset(val_recs, tokenizer=tokenizer, max_length=args.max_length, strict_verified_only=True)
    test_ds = LegalNERDataset(test_recs, tokenizer=tokenizer, max_length=args.max_length, strict_verified_only=True)

    trainer = LegalNERTrainer(
        model_name_or_path=args.model_name,
        output_dir="models/legal_ner_inlegalbert",
        learning_rate=args.lr,
        weight_decay=0.01,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=2,
        use_class_weights=True,
        class_weight_mode="sqrt",
        tokenizer=tokenizer,
    )

    artifacts = trainer.train(train_ds, val_ds, test_ds)
    elapsed = round(time.time() - t0, 2)
    artifacts["training_time_seconds"] = elapsed
    artifacts["dataset_counts"] = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}

    # Copy best_checkpoint -> best_tuned_checkpoint for API compatibility
    best_src = "models/legal_ner_inlegalbert/best_checkpoint"
    best_dst = "models/legal_ner_inlegalbert/best_tuned_checkpoint"
    if os.path.exists(best_src):
        os.makedirs(best_dst, exist_ok=True)
        import shutil
        for fname in os.listdir(best_src):
            shutil.copy2(os.path.join(best_src, fname), os.path.join(best_dst, fname))

    out_path = "data/reports/model_evaluation/legal_ner_evaluation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    test_eval = artifacts.get("test_evaluation") or {}
    print(f"\n[NER Done in {elapsed}s] Best Epoch: {artifacts['best_epoch']} | Best Val F1: {artifacts['best_val_f1']:.4f}")
    print(f"Test Micro-F1: {test_eval.get('overall_f1', 0):.4f} | Macro-F1: {test_eval.get('macro_f1', 0):.4f}")
    print(f"Saved evaluation report to {out_path}")
    return artifacts


def run_rr_training(args):
    print("\n" + "=" * 75)
    print(f"FINE-TUNING {args.model_name} FOR RHETORICAL ROLE CLASSIFICATION")
    print("=" * 75)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    train_recs = load_parquet_records("data/training/verified/rr_train_verified.parquet", args.max_train_samples)
    val_recs = load_parquet_records("data/training/verified/rr_val_verified.parquet", args.max_val_samples)
    test_recs = load_parquet_records("data/training/verified/rr_test_verified.parquet", args.max_test_samples)

    print(f"Loaded RR splits -> Train: {len(train_recs)}, Val: {len(val_recs)}, Test: {len(test_recs)}")

    train_ds = RhetoricalRoleDataset(train_recs, tokenizer=tokenizer, max_length=args.max_length, strict_verified_only=True)
    val_ds = RhetoricalRoleDataset(val_recs, tokenizer=tokenizer, max_length=args.max_length, strict_verified_only=True)
    test_ds = RhetoricalRoleDataset(test_recs, tokenizer=tokenizer, max_length=args.max_length, strict_verified_only=True)

    trainer = RhetoricalRoleTrainer(
        model_name_or_path=args.model_name,
        output_dir="models/rhetorical_roles_inlegalbert",
        learning_rate=args.lr,
        weight_decay=0.01,
        batch_size=args.batch_size,
        epochs=args.epochs,
        patience=2,
        use_class_weights=True,
        class_weight_mode="sqrt",
        tokenizer=tokenizer,
    )

    artifacts = trainer.train(train_ds, val_ds, test_ds)
    elapsed = round(time.time() - t0, 2)
    artifacts["training_time_seconds"] = elapsed
    artifacts["dataset_counts"] = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}

    best_src = "models/rhetorical_roles_inlegalbert/best_checkpoint"
    best_dst = "models/rhetorical_roles_inlegalbert/best_tuned_checkpoint"
    if os.path.exists(best_src):
        os.makedirs(best_dst, exist_ok=True)
        import shutil
        for fname in os.listdir(best_src):
            shutil.copy2(os.path.join(best_src, fname), os.path.join(best_dst, fname))

    out_path = "data/reports/model_evaluation/rhetorical_evaluation.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(artifacts, f, indent=2)

    test_eval = artifacts.get("test_evaluation") or {}
    print(f"\n[RR Done in {elapsed}s] Best Epoch: {artifacts['best_epoch']} | Best Val Macro-F1: {artifacts['best_val_macro_f1']:.4f}")
    print(f"Test Accuracy: {test_eval.get('accuracy', 0):.4f} | Macro-F1: {test_eval.get('macro_f1', 0):.4f}")
    print(f"Saved evaluation report to {out_path}")
    return artifacts


def main():
    parser = argparse.ArgumentParser(description="Fine-tune InLegalBERT for Phase 2")
    parser.add_argument("--task", choices=["ner", "rr", "both"], default="both")
    parser.add_argument("--model_name", default="law-ai/InLegalBERT")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_val_samples", type=int, default=None)
    parser.add_argument("--max_test_samples", type=int, default=None)
    args = parser.parse_args()

    print(f"PyTorch Device: {'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')}")

    if args.task in ("ner", "both"):
        run_ner_training(args)
    if args.task in ("rr", "both"):
        run_rr_training(args)


if __name__ == "__main__":
    main()
