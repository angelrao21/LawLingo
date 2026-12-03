"""
scripts/phase10_improve_models.py - Phase 10 LegalNER & Rhetorical Role Model Improvements.

Strict Split Isolation:
- Model selection & hyperparameter tuning use ONLY train and val splits.
- Held-out test splits are evaluated ONCE at the end without influencing selection.
- Saves new checkpoints separately under models/*/phase10_checkpoint and models/baselines/.
"""

import json
import os
import pickle
import sys
import time
from typing import Any, Dict, List

import pyarrow.parquet as pq
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath("."))
from src.models.ner.dataset import LegalNERDataset
from src.models.ner.trainer import LegalNERTrainer
from src.models.rhetorical.dataset import RhetoricalRoleDataset
from src.models.rhetorical.metrics import CANONICAL_ROLES
from src.models.rhetorical.trainer import RhetoricalRoleTrainer

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tune_classical_rhetorical_baselines() -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print("PHASE 10A: TUNING CLASSICAL RHETORICAL ROLE MODELS (TRAIN -> VAL ONLY)")
    print("=" * 75)
    t0 = time.time()

    train_recs = pq.read_table("data/training/verified/rr_train_verified.parquet").to_pylist()
    val_recs = pq.read_table("data/training/verified/rr_val_verified.parquet").to_pylist()
    test_recs = pq.read_table("data/training/verified/rr_test_verified.parquet").to_pylist()

    tr_texts = [r["text"] for r in train_recs]
    tr_labels = [r["verified_primary_label"] for r in train_recs]
    va_texts = [r["text"] for r in val_recs]
    va_labels = [r["verified_primary_label"] for r in val_recs]
    te_texts = [r["text"] for r in test_recs]
    te_labels = [r["verified_primary_label"] for r in test_recs]

    classes = list(CANONICAL_ROLES)
    active_classes = sorted(list(set(te_labels)))

    candidates = [
        ("tfidf30k_logreg_C1", 30000, LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ("tfidf30k_logreg_C2", 30000, LogisticRegression(C=2.0, max_iter=1000, class_weight="balanced", random_state=42)),
        ("tfidf30k_linearsvc_C0.5", 30000, CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=42), cv=3)),
        ("tfidf30k_linearsvc_C1.0", 30000, CalibratedClassifierCV(LinearSVC(C=1.0, class_weight="balanced", random_state=42), cv=3)),
        ("tfidf30k_nb_a0.25", 30000, MultinomialNB(alpha=0.25)),
    ]

    val_trials = []
    best_name, best_val_f1, best_vec, best_clf = None, -1.0, None, None

    # Cache vectorizers by max_features
    vec_cache: Dict[int, Any] = {}
    for name, max_f, clf in candidates:
        if max_f not in vec_cache:
            vec = TfidfVectorizer(max_features=max_f, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
            X_tr = vec.fit_transform(tr_texts)
            X_va = vec.transform(va_texts)
            vec_cache[max_f] = (vec, X_tr, X_va)
        vec, X_tr, X_va = vec_cache[max_f]

        clf.fit(X_tr, tr_labels)
        va_preds = clf.predict(X_va)
        va_acc = float(accuracy_score(va_labels, va_preds))
        _, _, va_macro_f1, _ = precision_recall_fscore_support(
            va_labels, va_preds, labels=sorted(list(set(va_labels))), average="macro", zero_division=0
        )
        trial = {"name": name, "val_accuracy": round(va_acc, 4), "val_macro_f1": round(float(va_macro_f1), 4)}
        val_trials.append(trial)
        print(f"  [Val] {name:26s} | Acc={va_acc:.4f} | Macro-F1={va_macro_f1:.4f}")
        if va_macro_f1 > best_val_f1:
            best_val_f1 = float(va_macro_f1)
            best_name = name
            best_vec = vec
            best_clf = clf

    # Retrain best config on train+val, evaluate ONCE on held-out test
    all_texts = tr_texts + va_texts
    all_labels = tr_labels + va_labels
    final_vec = TfidfVectorizer(max_features=30000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_all = final_vec.fit_transform(all_texts)
    X_te = final_vec.transform(te_texts)

    best_clf.fit(X_all, all_labels)
    te_preds = best_clf.predict(X_te)
    te_acc = float(accuracy_score(te_labels, te_preds))
    te_p, te_r, te_macro_f1, _ = precision_recall_fscore_support(
        te_labels, te_preds, labels=active_classes, average="macro", zero_division=0
    )
    te_wf1 = float(
        precision_recall_fscore_support(te_labels, te_preds, labels=active_classes, average="weighted", zero_division=0)[2]
    )

    os.makedirs("models/baselines", exist_ok=True)
    with open("models/baselines/phase10_rr_best_classical.pkl", "wb") as f:
        pickle.dump({"model_name": best_name, "vectorizer": final_vec, "classifier": best_clf}, f)

    print(f"  -> Best Val Classical: {best_name} | Test Acc={te_acc:.4f} | Test Macro-F1={te_macro_f1:.4f}")
    return {
        "best_model_name": best_name,
        "val_trials": val_trials,
        "test_evaluation": {
            "accuracy": round(te_acc, 4),
            "macro_precision": round(float(te_p), 4),
            "macro_recall": round(float(te_r), 4),
            "macro_f1": round(float(te_macro_f1), 4),
            "weighted_f1": round(te_wf1, 4),
            "confusion_matrix": confusion_matrix(te_labels, te_preds, labels=classes).tolist(),
        },
        "elapsed_seconds": round(time.time() - t0, 2),
    }


def train_phase10_rhetorical_transformer() -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print("PHASE 10B: TRAINING FULL-DATA RHETORICAL ROLE TRANSFORMER (25,418 SENTENCES)")
    print("=" * 75)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_recs = pq.read_table("data/training/verified/rr_train_verified.parquet").to_pylist()
    val_recs = pq.read_table("data/training/verified/rr_val_verified.parquet").to_pylist()
    test_recs = pq.read_table("data/training/verified/rr_test_verified.parquet").to_pylist()

    train_ds = RhetoricalRoleDataset(train_recs, tokenizer=tokenizer, max_length=128)
    val_ds = RhetoricalRoleDataset(val_recs, tokenizer=tokenizer, max_length=128)
    test_ds = RhetoricalRoleDataset(test_recs, tokenizer=tokenizer, max_length=128)

    out_dir = "models/rhetorical_roles_minilm/phase10_checkpoint"
    trainer = RhetoricalRoleTrainer(
        model_name_or_path=BASE_MODEL,
        output_dir=out_dir,
        learning_rate=4e-5,
        weight_decay=0.01,
        batch_size=32,
        epochs=4,
        patience=2,
        use_class_weights=True,
        class_weight_mode="sqrt",
        tokenizer=tokenizer,
    )
    artifacts = trainer.train(train_ds, val_ds, test_ds)
    artifacts["training_time_seconds"] = round(time.time() - t0, 2)
    artifacts["dataset_counts"] = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    print(
        f"  -> RR Phase 10 Done in {artifacts['training_time_seconds']}s | "
        f"Test Acc={artifacts['test_evaluation']['accuracy']:.4f} | "
        f"Macro-F1={artifacts['test_evaluation']['macro_f1']:.4f}"
    )
    return artifacts


def train_phase10_ner_transformer() -> Dict[str, Any]:
    print("\n" + "=" * 75)
    print("PHASE 10C: TRAINING PRECISION-BALANCED LEGAL NER TRANSFORMER (UNWEIGHTED CE)")
    print("=" * 75)
    t0 = time.time()

    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    train_recs = pq.read_table("data/training/verified/ner_train_verified.parquet").to_pylist()
    val_recs = pq.read_table("data/training/verified/ner_val_verified.parquet").to_pylist()
    test_recs = pq.read_table("data/training/verified/ner_test_verified.parquet").to_pylist()

    train_ds = LegalNERDataset(train_recs, tokenizer=tokenizer, max_length=256, strict_verified_only=True)
    val_ds = LegalNERDataset(val_recs, tokenizer=tokenizer, max_length=256, strict_verified_only=True)
    test_ds = LegalNERDataset(test_recs, tokenizer=tokenizer, max_length=256, strict_verified_only=True)

    out_dir = "models/legal_ner_minilm/phase10_checkpoint"
    trainer = LegalNERTrainer(
        model_name_or_path=BASE_MODEL,
        output_dir=out_dir,
        learning_rate=4e-5,
        weight_decay=0.01,
        batch_size=32,
        epochs=4,
        patience=2,
        use_class_weights=False,
        class_weight_mode="none",
        tokenizer=tokenizer,
    )
    artifacts = trainer.train(train_ds, val_ds, test_ds)
    artifacts["training_time_seconds"] = round(time.time() - t0, 2)
    artifacts["dataset_counts"] = {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)}
    te = artifacts["test_evaluation"]
    print(
        f"  -> NER Phase 10 Done in {artifacts['training_time_seconds']}s | "
        f"Test Micro-F1={te['overall_f1']:.4f} | Macro-F1={te['macro_f1']:.4f} | "
        f"P={te['overall_precision']:.4f} R={te['overall_recall']:.4f}"
    )
    return artifacts


def main():
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

    classical_res = tune_classical_rhetorical_baselines()
    rr_res = train_phase10_rhetorical_transformer()
    ner_res = train_phase10_ner_transformer()

    summary = {
        "backbone": BASE_MODEL,
        "hardware": "CPU",
        "classical_rhetorical_tuned": classical_res,
        "rhetorical_roles_phase10": rr_res,
        "legal_ner_phase10": ner_res,
    }
    out_path = "data/reports/model_evaluation/phase10_model_improvements.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved Phase 10 model improvement report to {out_path}")


if __name__ == "__main__":
    main()
