"""
LawLingo Rhetorical Role Sequence Classification Fine-Tuning Engine.

Implements PyTorch and Hugging Face transformer sequence classification fine-tuning
using InLegalBERT and baseline transformers. Features:
- Class-weighted CrossEntropyLoss for class imbalance mitigation
- Validation-based best checkpoint selection on Macro-F1
- Early stopping
- Multi-class evaluation (Accuracy, Macro-F1, Weighted-F1, Per-Class P/R/F1, Confusion Matrix)
- Baseline comparison against position-heuristic model
- Misclassification error analysis and artifact serialization
"""

import os
import json
import random
from typing import Dict, List, Any, Optional
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import (
    AutoConfig,
    AutoTokenizer,
    AutoModelForSequenceClassification,
    get_linear_schedule_with_warmup,
)

from src.models.rhetorical.metrics import (
    ROLE2ID,
    ID2ROLE,
    CANONICAL_ROLES,
    compute_sequence_metrics,
    extract_misclassifications,
)
from src.models.rhetorical.baseline import PositionHeuristicRhetoricalBaseline


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def collate_rhetorical_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    input_ids = torch.stack([item["input_ids"] for item in batch])
    attention_mask = torch.stack([item["attention_mask"] for item in batch])
    labels = torch.stack([item["label"] for item in batch])

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "example_ids": [item["example_id"] for item in batch],
        "texts": [item["text"] for item in batch],
        "gold_roles": [item["gold_role"] for item in batch],
    }


class RhetoricalRoleTrainer:
    def __init__(
        self,
        model_name_or_path: str = "law-ai/InLegalBERT",
        output_dir: str = "models/rhetorical_roles_inlegalbert",
        learning_rate: float = 2e-5,
        weight_decay: float = 0.01,
        batch_size: int = 8,
        epochs: int = 5,
        warmup_ratio: float = 0.1,
        seed: int = 42,
        patience: int = 3,
        use_class_weights: bool = True,
        class_weight_mode: str = "sqrt",
        tokenizer: Optional[Any] = None,
    ):
        self.model_name_or_path = model_name_or_path
        self.output_dir = output_dir
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.warmup_ratio = warmup_ratio
        self.seed = seed
        self.patience = patience
        self.use_class_weights = use_class_weights
        self.class_weight_mode = class_weight_mode

        set_seed(self.seed)
        self.device = get_device()

        # Tokenizer
        if tokenizer is not None:
            self.tokenizer = tokenizer
        else:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(self.model_name_or_path)
            except Exception:
                fallback_path = "sentence-transformers/all-MiniLM-L6-v2"
                self.tokenizer = AutoTokenizer.from_pretrained(fallback_path)

        self.role2id = ROLE2ID
        self.id2role = ID2ROLE

    def train(
        self,
        train_dataset: Any,
        val_dataset: Any,
        test_dataset: Optional[Any] = None,
    ) -> Dict[str, Any]:
        os.makedirs(self.output_dir, exist_ok=True)

        # 1. Initialize Model
        config = AutoConfig.from_pretrained(
            self.model_name_or_path,
            num_labels=len(self.role2id),
            id2label=self.id2role,
            label2id=self.role2id,
        )
        model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            config=config,
            ignore_mismatched_sizes=True,
        )
        model.to(self.device)

        # 2. Data Loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_rhetorical_batch,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_rhetorical_batch,
        )

        # 3. Class Imbalance Weighting
        if self.use_class_weights and hasattr(train_dataset, "compute_class_weights"):
            class_weights = train_dataset.compute_class_weights(mode=self.class_weight_mode).to(self.device)
            loss_fn = nn.CrossEntropyLoss(weight=class_weights)
        else:
            loss_fn = nn.CrossEntropyLoss()

        # 4. Optimizer & LR Scheduler
        no_decay = ["bias", "LayerNorm.weight"]
        optimizer_grouped_parameters = [
            {
                "params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
                "weight_decay": self.weight_decay,
            },
            {
                "params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
                "weight_decay": 0.0,
            },
        ]
        optimizer = torch.optim.AdamW(optimizer_grouped_parameters, lr=self.learning_rate)

        total_steps = len(train_loader) * self.epochs
        warmup_steps = int(total_steps * self.warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(
            optimizer, num_warmup_steps=warmup_steps, num_training_steps=total_steps
        )

        # 5. Training Loop with Early Stopping on Macro-F1
        training_logs = []
        best_val_macro_f1 = -1.0
        best_epoch = -1
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            model.train()
            total_train_loss = 0.0

            for batch in train_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

                loss = loss_fn(logits, labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)

            # Evaluate on Validation Set
            val_results = self.evaluate_dataset(model, val_loader, loss_fn)
            val_loss = val_results["loss"]
            val_macro_f1 = val_results["metrics"]["macro_f1"]
            val_acc = val_results["metrics"]["accuracy"]

            log_entry = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_accuracy": val_acc,
                "val_macro_f1": val_macro_f1,
                "val_weighted_f1": val_results["metrics"]["weighted_f1"],
            }
            training_logs.append(log_entry)

            # Checkpoint Selection
            if val_macro_f1 > best_val_macro_f1:
                best_val_macro_f1 = val_macro_f1
                best_epoch = epoch
                patience_counter = 0
                # Save best checkpoint
                best_ckpt_dir = os.path.join(self.output_dir, "best_checkpoint")
                model.save_pretrained(best_ckpt_dir)
                self.tokenizer.save_pretrained(best_ckpt_dir)
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    break

        # 6. Final Evaluation on Untouched Test Set
        test_results = None
        baseline_results = None
        misclassifications = None

        if test_dataset is not None:
            best_ckpt_dir = os.path.join(self.output_dir, "best_checkpoint")
            if os.path.exists(best_ckpt_dir):
                eval_model = AutoModelForSequenceClassification.from_pretrained(best_ckpt_dir)
                eval_model.to(self.device)
            else:
                eval_model = model

            test_loader = DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                collate_fn=collate_rhetorical_batch,
            )
            test_results = self.evaluate_dataset(eval_model, test_loader, loss_fn)

            # Baseline Evaluation
            baseline = PositionHeuristicRhetoricalBaseline()
            test_texts = [item.get("text", "") for item in test_dataset.active_records]
            test_positions = [item.get("paragraph_position", -1) for item in test_dataset.active_records]
            test_gold = [item.get("verified_primary_label") or item.get("suggested_label") for item in test_dataset.active_records]

            baseline_results = baseline.evaluate_batch(test_texts, test_positions, test_gold)

            # Misclassification Analysis
            misclassifications = extract_misclassifications(
                example_ids=[item.get("example_id", "") for item in test_dataset.active_records],
                texts=test_texts,
                predictions=test_results["predictions"],
                references=test_results["references"],
            )

        # 7. Save All Artifacts
        artifacts = {
            "model_architecture": self.model_name_or_path,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_macro_f1,
            "hyperparameters": {
                "learning_rate": self.learning_rate,
                "weight_decay": self.weight_decay,
                "batch_size": self.batch_size,
                "epochs": self.epochs,
                "warmup_ratio": self.warmup_ratio,
                "seed": self.seed,
                "patience": self.patience,
                "use_class_weights": self.use_class_weights,
                "class_weight_mode": self.class_weight_mode,
            },
            "training_logs": training_logs,
            "test_evaluation": test_results["metrics"] if test_results else None,
            "baseline_comparison": baseline_results,
            "misclassification_summary": {
                "total_errors": len(misclassifications) if misclassifications else 0,
                "error_samples": misclassifications[:10] if misclassifications else [],
            },
        }

        with open(os.path.join(self.output_dir, "training_summary.json"), "w", encoding="utf-8") as f:
            json.dump(artifacts, f, indent=2)

        return artifacts

    def evaluate_dataset(
        self, model: nn.Module, data_loader: DataLoader, loss_fn: nn.Module
    ) -> Dict[str, Any]:
        model.eval()
        total_loss = 0.0
        all_preds = []
        all_golds = []

        with torch.no_grad():
            for batch in data_loader:
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits
                loss = loss_fn(logits, labels)
                total_loss += loss.item()

                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                labels_np = labels.cpu().numpy()

                for p, l in zip(preds, labels_np):
                    all_preds.append(self.id2role[p])
                    all_golds.append(self.id2role[l])

        avg_loss = total_loss / len(data_loader) if len(data_loader) > 0 else 0.0
        metrics = compute_sequence_metrics(all_preds, all_golds, classes=CANONICAL_ROLES)

        return {
            "loss": avg_loss,
            "metrics": metrics,
            "predictions": all_preds,
            "references": all_golds,
        }

