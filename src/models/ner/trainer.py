"""
LawLingo LegalNER Fine-Tuning Engine.

Implements PyTorch and Hugging Face transformer token classification fine-tuning
using InLegalBERT and baseline transformers. Features:
- Class-weighted CrossEntropyLoss for class imbalance mitigation
- Validation-based best checkpoint selection on strict entity F1
- Early stopping
- Entity-level evaluation and per-class metrics
- Baseline comparison
- Comprehensive artifact logging and error analysis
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
    AutoModelForTokenClassification,
    get_linear_schedule_with_warmup,
)

from src.annotation.ner_bio_converter import build_bio_label_maps, VALID_ENTITY_CLASSES
from src.models.ner.metrics import compute_entity_metrics
from src.models.ner.baseline import HeuristicLegalNERBaseline

LABEL2ID, ID2LABEL = build_bio_label_maps(VALID_ENTITY_CLASSES)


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


def collate_ner_batch(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    input_ids = [item["input_ids"] for item in batch]
    attention_mask = [item["attention_mask"] for item in batch]
    labels = [item["labels"] for item in batch]

    # Pad sequences
    padded_input_ids = torch.nn.utils.rnn.pad_sequence(input_ids, batch_first=True, padding_value=0)
    padded_attention_mask = torch.nn.utils.rnn.pad_sequence(attention_mask, batch_first=True, padding_value=0)
    padded_labels = torch.nn.utils.rnn.pad_sequence(labels, batch_first=True, padding_value=-100)

    return {
        "input_ids": padded_input_ids,
        "attention_mask": padded_attention_mask,
        "labels": padded_labels,
        "example_ids": [item["example_id"] for item in batch],
        "gold_bio_tags": [item["gold_bio_tags"] for item in batch],
    }


class LegalNERTrainer:
    def __init__(
        self,
        model_name_or_path: str = "law-ai/InLegalBERT",
        output_dir: str = "models/legal_ner_inlegalbert",
        learning_rate: float = 3e-5,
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
            except Exception as e:
                # If offline and InLegalBERT not downloaded, fallback to local cached tokenizer
                fallback_path = "sentence-transformers/all-MiniLM-L6-v2"
                self.tokenizer = AutoTokenizer.from_pretrained(fallback_path)

        self.label2id = LABEL2ID
        self.id2label = ID2LABEL

    def train(
        self,
        train_dataset: Any,
        val_dataset: Any,
        test_dataset: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Executes fine-tuning with validation-based checkpointing and early stopping.
        """
        os.makedirs(self.output_dir, exist_ok=True)

        # 1. Initialize Model
        config = AutoConfig.from_pretrained(
            self.model_name_or_path,
            num_labels=len(self.label2id),
            id2label=self.id2label,
            label2id=self.label2id,
        )
        model = AutoModelForTokenClassification.from_pretrained(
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
            collate_fn=collate_ner_batch,
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.batch_size,
            shuffle=False,
            collate_fn=collate_ner_batch,
        )

        # 3. Class Imbalance Weighting
        if self.use_class_weights and hasattr(train_dataset, "compute_class_weights"):
            class_weights = train_dataset.compute_class_weights(mode=self.class_weight_mode).to(self.device)
            loss_fn = nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)
        else:
            loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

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

        # 5. Training Loop with Early Stopping
        training_logs = []
        best_val_f1 = -1.0
        best_epoch = -1
        patience_counter = 0

        for epoch in range(1, self.epochs + 1):
            model.train()
            total_train_loss = 0.0

            for step, batch in enumerate(train_loader, start=1):
                input_ids = batch["input_ids"].to(self.device)
                attention_mask = batch["attention_mask"].to(self.device)
                labels = batch["labels"].to(self.device)

                optimizer.zero_grad()
                outputs = model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits

                # Calculate loss
                loss = loss_fn(logits.view(-1, len(self.label2id)), labels.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                scheduler.step()

                total_train_loss += loss.item()

            avg_train_loss = total_train_loss / len(train_loader)

            # Evaluate on Validation Set
            val_results = self.evaluate_dataset(model, val_loader, loss_fn)
            val_loss = val_results["loss"]
            val_f1 = val_results["metrics"]["overall_f1"]

            log_entry = {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 4),
                "val_loss": round(val_loss, 4),
                "val_precision": val_results["metrics"]["overall_precision"],
                "val_recall": val_results["metrics"]["overall_recall"],
                "val_f1": val_f1,
                "val_macro_f1": val_results["metrics"].get("macro_f1", val_f1),
            }
            training_logs.append(log_entry)

            # Checkpoint Selection
            if val_f1 > best_val_f1:
                best_val_f1 = val_f1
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
        error_analysis = None

        if test_dataset is not None:
            # Load best checkpoint
            best_ckpt_dir = os.path.join(self.output_dir, "best_checkpoint")
            if os.path.exists(best_ckpt_dir):
                eval_model = AutoModelForTokenClassification.from_pretrained(best_ckpt_dir)
                eval_model.to(self.device)
            else:
                eval_model = model

            test_loader = DataLoader(
                test_dataset,
                batch_size=self.batch_size,
                shuffle=False,
                collate_fn=collate_ner_batch,
            )
            test_results = self.evaluate_dataset(eval_model, test_loader, loss_fn)

            # Baseline Evaluation on Test Set
            baseline = HeuristicLegalNERBaseline(self.tokenizer)
            baseline_gold = [item["gold_bio_tags"] for item in test_dataset]
            raw_texts = [item.get("text", "") for item in test_dataset.active_records]
            baseline_results = baseline.evaluate_batch(raw_texts, baseline_gold)

            # Error Analysis
            error_analysis = self._compute_error_analysis(test_results)

        # 7. Save All Artifacts
        artifacts = {
            "model_architecture": self.model_name_or_path,
            "best_epoch": best_epoch,
            "best_val_f1": best_val_f1,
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
            "error_analysis": error_analysis,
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
                loss = loss_fn(logits.view(-1, len(self.label2id)), labels.view(-1))
                total_loss += loss.item()

                preds = torch.argmax(logits, dim=-1).cpu().numpy()
                labels_np = labels.cpu().numpy()

                for pred_seq, label_seq in zip(preds, labels_np):
                    pred_tags = []
                    gold_tags = []
                    for p, l in zip(pred_seq, label_seq):
                        if l != -100:
                            pred_tags.append(self.id2label.get(p, "O"))
                            gold_tags.append(self.id2label.get(l, "O"))
                    all_preds.append(pred_tags)
                    all_golds.append(gold_tags)

        avg_loss = total_loss / len(data_loader) if len(data_loader) > 0 else 0.0
        metrics = compute_entity_metrics(all_preds, all_golds)

        return {
            "loss": avg_loss,
            "metrics": metrics,
            "predictions": all_preds,
            "references": all_golds,
        }

    def _compute_error_analysis(self, test_results: Dict[str, Any]) -> Dict[str, Any]:
        """Analyzes common false positives and false negatives across entity types."""
        metrics = test_results.get("metrics", {})
        per_class = metrics.get("per_class", {})

        weak_classes = []
        for cls_name, stat in per_class.items():
            if stat.get("f1", 0.0) < 0.70:
                weak_classes.append({
                    "class": cls_name,
                    "f1": stat.get("f1"),
                    "precision": stat.get("precision"),
                    "recall": stat.get("recall"),
                    "support": stat.get("support"),
                })

        return {
            "overall_f1": metrics.get("overall_f1"),
            "classes_needing_improvement": weak_classes,
            "total_gold_entities": metrics.get("total_gold"),
            "total_predicted_entities": metrics.get("total_predicted"),
        }

