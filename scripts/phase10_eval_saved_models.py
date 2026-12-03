"""
scripts/phase10_eval_saved_models.py - Evaluate Phase 10 Classical RR & Saved Full-Data RR Transformer,
and run a fast 2-epoch unweighted LegalNER experiment (4,000 train paragraphs) to test precision balance.
"""

import json
import os
import pickle
import sys
import time

import pyarrow.parquet as pq
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from transformers import AutoModelForSequenceClassification, AutoTokenizer
import torch

sys.path.insert(0, os.path.abspath("."))
from src.models.ner.dataset import LegalNERDataset
from src.models.ner.trainer import LegalNERTrainer
from src.models.rhetorical.metrics import CANONICAL_ROLES


def eval_saved_rr_checkpoint(ckpt_dir: str):
    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    model.eval()

    test_recs = pq.read_table("data/training/verified/rr_test_verified.parquet").to_pylist()
    texts = [r["text"] for r in test_recs]
    gold = [r["verified_primary_label"] for r in test_recs]

    id2label = model.config.id2label
    preds = []
    bs = 64
    with torch.no_grad():
        for i in range(0, len(texts), bs):
            enc = tokenizer(texts[i : i + bs], padding=True, truncation=True, max_length=128, return_tensors="pt")
            logits = model(**enc).logits
            pred_ids = torch.argmax(logits, dim=-1).tolist()
            for pid in pred_ids:
                lbl = id2label.get(pid) or id2label.get(str(pid), "REASONING")
                preds.append(lbl)

    classes = list(CANONICAL_ROLES)
    active = sorted(list(set(gold)))
    acc = float(accuracy_score(gold, preds))
    p, r, macro_f1, _ = precision_recall_fscore_support(gold, preds, labels=active, average="macro", zero_division=0)
    wf1 = float(precision_recall_fscore_support(gold, preds, labels=active, average="weighted", zero_division=0)[2])
    p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(gold, preds, labels=classes, zero_division=0)
    per_class = {
        cls: {"precision": round(float(p_c[i]), 4), "recall": round(float(r_c[i]), 4), "f1": round(float(f1_c[i]), 4), "support": int(sup_c[i])}
        for i, cls in enumerate(classes)
    }
    return {
        "checkpoint": ckpt_dir,
        "test_evaluation": {
            "accuracy": round(acc, 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(wf1, 4),
            "per_class": per_class,
            "confusion_matrix": confusion_matrix(gold, preds, labels=classes).tolist(),
        },
    }


def eval_saved_classical():
    with open("models/baselines/phase10_rr_best_classical.pkl", "rb") as f:
        obj = pickle.load(f)
    test_recs = pq.read_table("data/training/verified/rr_test_verified.parquet").to_pylist()
    te_texts = [r["text"] for r in test_recs]
    te_labels = [r["verified_primary_label"] for r in test_recs]
    preds = obj["classifier"].predict(obj["vectorizer"].transform(te_texts))
    classes = list(CANONICAL_ROLES)
    active = sorted(list(set(te_labels)))
    acc = float(accuracy_score(te_labels, preds))
    p, r, mf1, _ = precision_recall_fscore_support(te_labels, preds, labels=active, average="macro", zero_division=0)
    wf1 = float(precision_recall_fscore_support(te_labels, preds, labels=active, average="weighted", zero_division=0)[2])
    return {
        "best_model_name": obj["model_name"],
        "test_evaluation": {
            "accuracy": round(acc, 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(mf1), 4),
            "weighted_f1": round(wf1, 4),
            "confusion_matrix": confusion_matrix(te_labels, preds, labels=classes).tolist(),
        },
    }


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    classical_res = eval_saved_classical()
    print(f"[Classical RR Tuned] Acc={classical_res['test_evaluation']['accuracy']} | Macro-F1={classical_res['test_evaluation']['macro_f1']}")

    rr_res = eval_saved_rr_checkpoint("models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint")
    print(f"[Transformer RR Full-Data] Acc={rr_res['test_evaluation']['accuracy']} | Macro-F1={rr_res['test_evaluation']['macro_f1']}")

    # Fast 2-epoch unweighted LegalNER experiment (4,000 train paragraphs)
    t0 = time.time()
    base = "sentence-transformers/all-MiniLM-L6-v2"
    tok = AutoTokenizer.from_pretrained(base)
    ner_tr = pq.read_table("data/training/verified/ner_train_verified.parquet").to_pylist()[:4000]
    ner_va = pq.read_table("data/training/verified/ner_val_verified.parquet").to_pylist()
    ner_te = pq.read_table("data/training/verified/ner_test_verified.parquet").to_pylist()
    tr_ds = LegalNERDataset(ner_tr, tokenizer=tok, max_length=256, strict_verified_only=True)
    va_ds = LegalNERDataset(ner_va, tokenizer=tok, max_length=256, strict_verified_only=True)
    te_ds = LegalNERDataset(ner_te, tokenizer=tok, max_length=256, strict_verified_only=True)
    trainer = LegalNERTrainer(
        model_name_or_path=base,
        output_dir="models/legal_ner_minilm/phase10_checkpoint",
        learning_rate=4e-5,
        weight_decay=0.01,
        batch_size=32,
        epochs=2,
        patience=2,
        use_class_weights=False,
        class_weight_mode="none",
        tokenizer=tok,
    )
    ner_res = trainer.train(tr_ds, va_ds, te_ds)
    ner_res["training_time_seconds"] = round(time.time() - t0, 2)
    ner_res["dataset_counts"] = {"train": len(tr_ds), "val": len(va_ds), "test": len(te_ds)}
    te = ner_res["test_evaluation"]
    print(f"[LegalNER Unweighted 2ep] Micro-F1={te['overall_f1']} | Macro-F1={te['macro_f1']} | P={te['overall_precision']} R={te['overall_recall']}")

    summary = {
        "backbone": base,
        "hardware": "CPU",
        "classical_rhetorical_tuned": classical_res,
        "rhetorical_roles_phase10": rr_res,
        "legal_ner_phase10": ner_res,
    }
    out_path = "data/reports/model_evaluation/phase10_model_improvements.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
