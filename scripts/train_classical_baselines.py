"""
train_classical_baselines.py - Reproducible Classical ML Baselines & Model Evaluation for Phase 2.

Implements:
1. Supervised training of classical ML baselines for Rhetorical Role Classification
   on the expanded verified LegalEval (InRhetoricalRoles) dataset:
   - Train/Val: 28,986 sentences across 244 judgments
   - Held-out Test: 2,890 sentences across 30 unseen judgments
   - Models: TF-IDF + Logistic Regression (balanced) & TF-IDF + Multinomial Naive Bayes
2. Evaluation of Heuristic LegalNER Baseline on the expanded LegalEval (InLegalNER) test set
   (949 held-out paragraphs, 1,876 entities) using law-ai/InLegalBERT tokenizer alignment.
3. Saves models under models/baselines/ and metrics under data/reports/model_evaluation/.
"""

import json
import os
import pickle
import sys
from collections import Counter

import pyarrow.parquet as pq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.naive_bayes import MultinomialNB
from transformers import AutoTokenizer

sys.path.insert(0, os.path.abspath("."))
from src.models.ner.baseline import HeuristicLegalNERBaseline
from src.models.ner.metrics import compute_entity_metrics
from src.models.rhetorical.metrics import CANONICAL_ROLES


def train_and_eval_rhetorical_baselines():
    print("=" * 75)
    print("1. TRAINING & EVALUATING CLASSICAL BASELINES FOR RHETORICAL ROLES")
    print("=" * 75)

    train_recs = pq.read_table("data/training/verified/rr_train_verified.parquet").to_pylist()
    val_recs = pq.read_table("data/training/verified/rr_val_verified.parquet").to_pylist()
    test_recs = pq.read_table("data/training/verified/rr_test_verified.parquet").to_pylist()

    all_train = train_recs + val_recs
    train_texts = [r["text"] for r in all_train]
    train_labels = [r["verified_primary_label"] for r in all_train]

    test_texts = [r["text"] for r in test_recs]
    test_labels = [r["verified_primary_label"] for r in test_recs]

    # Active classes in LegalEval (exclude 0-support classes from macro average reporting if needed,
    # while keeping full 7x7 confusion matrix for schema consistency)
    classes = list(CANONICAL_ROLES)
    active_classes = sorted(list(set(test_labels)))

    print(f"Train+Val sentences: {len(train_texts)} | Held-out Test sentences: {len(test_texts)}")
    print(f"Test label distribution: {dict(Counter(test_labels))}")

    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    X_train = tfidf.fit_transform(train_texts)
    X_test = tfidf.transform(test_texts)

    # 1. Logistic Regression
    lr = LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=42)
    lr.fit(X_train, train_labels)
    lr_preds = lr.predict(X_test)

    lr_acc = float(accuracy_score(test_labels, lr_preds))
    lr_p, lr_r, lr_f1, _ = precision_recall_fscore_support(
        test_labels, lr_preds, labels=active_classes, average="macro", zero_division=0
    )
    lr_wf1 = float(
        precision_recall_fscore_support(
            test_labels, lr_preds, labels=active_classes, average="weighted", zero_division=0
        )[2]
    )
    lr_cm = confusion_matrix(test_labels, lr_preds, labels=classes).tolist()

    p_c, r_c, f1_c, sup_c = precision_recall_fscore_support(test_labels, lr_preds, labels=classes, zero_division=0)
    lr_per_class = {
        cls: {
            "precision": round(float(p_c[i]), 4),
            "recall": round(float(r_c[i]), 4),
            "f1": round(float(f1_c[i]), 4),
            "support": int(sup_c[i]),
        }
        for i, cls in enumerate(classes)
    }

    # 2. Multinomial Naive Bayes
    nb = MultinomialNB(alpha=0.5)
    nb.fit(X_train, train_labels)
    nb_preds = nb.predict(X_test)

    nb_acc = float(accuracy_score(test_labels, nb_preds))
    nb_p, nb_r, nb_f1, _ = precision_recall_fscore_support(
        test_labels, nb_preds, labels=active_classes, average="macro", zero_division=0
    )
    nb_wf1 = float(
        precision_recall_fscore_support(
            test_labels, nb_preds, labels=active_classes, average="weighted", zero_division=0
        )[2]
    )
    nb_cm = confusion_matrix(test_labels, nb_preds, labels=classes).tolist()

    p_nb, r_nb, f1_nb, sup_nb = precision_recall_fscore_support(test_labels, nb_preds, labels=classes, zero_division=0)
    nb_per_class = {
        cls: {
            "precision": round(float(p_nb[i]), 4),
            "recall": round(float(r_nb[i]), 4),
            "f1": round(float(f1_nb[i]), 4),
            "support": int(sup_nb[i]),
        }
        for i, cls in enumerate(classes)
    }

    # Save checkpoints
    os.makedirs("models/baselines", exist_ok=True)
    with open("models/baselines/rhetorical_tfidf.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    with open("models/baselines/rhetorical_logreg.pkl", "wb") as f:
        pickle.dump(lr, f)
    with open("models/baselines/rhetorical_nb.pkl", "wb") as f:
        pickle.dump(nb, f)

    print(f"  [TF-IDF + Logistic Regression] Acc: {lr_acc:.4f} | Macro-F1: {lr_f1:.4f} | Weighted-F1: {lr_wf1:.4f}")
    print(f"  [TF-IDF + Naive Bayes]         Acc: {nb_acc:.4f} | Macro-F1: {nb_f1:.4f} | Weighted-F1: {nb_wf1:.4f}")

    return {
        "dataset_splits": {"train_val_sentences": len(all_train), "test_sentences": len(test_recs)},
        "classes": classes,
        "active_classes": active_classes,
        "logistic_regression": {
            "accuracy": round(lr_acc, 4),
            "macro_precision": round(float(lr_p), 4),
            "macro_recall": round(float(lr_r), 4),
            "macro_f1": round(float(lr_f1), 4),
            "weighted_f1": round(lr_wf1, 4),
            "per_class": lr_per_class,
            "confusion_matrix": lr_cm,
        },
        "naive_bayes": {
            "accuracy": round(nb_acc, 4),
            "macro_precision": round(float(nb_p), 4),
            "macro_recall": round(float(nb_r), 4),
            "macro_f1": round(float(nb_f1), 4),
            "weighted_f1": round(nb_wf1, 4),
            "per_class": nb_per_class,
            "confusion_matrix": nb_cm,
        },
    }


def evaluate_ner_heuristic_baseline():
    print("\n" + "=" * 75)
    print("2. EVALUATING HEURISTIC LEGALNER BASELINE ON EXPANDED TEST SET")
    print("=" * 75)

    tokenizer = AutoTokenizer.from_pretrained("law-ai/InLegalBERT")
    test_recs = pq.read_table("data/training/verified/ner_test_verified.parquet").to_pylist()

    baseline = HeuristicLegalNERBaseline(tokenizer)
    raw_texts = [r["text"] for r in test_recs]
    gold_bio = [r["bio_tags"] for r in test_recs]

    metrics = baseline.evaluate_batch(raw_texts, gold_bio)
    print(
        f"  [Heuristic LegalNER Baseline] Micro-F1: {metrics['overall_f1']:.4f} | "
        f"Precision: {metrics['overall_precision']:.4f} | Recall: {metrics['overall_recall']:.4f}"
    )
    return metrics


if __name__ == "__main__":
    rr_baselines = train_and_eval_rhetorical_baselines()
    ner_baseline = evaluate_ner_heuristic_baseline()

    combined = {
        "rhetorical_role_baselines": rr_baselines,
        "legal_ner_heuristic_baseline": ner_baseline,
    }

    out_path = "data/reports/model_evaluation/classical_baselines_metrics.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(combined, f, indent=2)

    print(f"\n[+] Classical Baseline Metrics saved to: {out_path}")
