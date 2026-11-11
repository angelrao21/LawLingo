"""
LawLingo Rhetorical Role Classification Metrics.

Computes multi-class sequence classification metrics:
- Overall Accuracy
- Macro-averaged F1 (unweighted mean across classes)
- Weighted-averaged F1 (weighted by class support)
- Per-class Precision, Recall, F1, and Support
- Confusion Matrix (7x7)
- Misclassification Analysis
"""

from typing import List, Dict, Any, Tuple
from collections import Counter, defaultdict

CANONICAL_ROLES = [
    "FACTS",
    "ISSUES",
    "ARGUMENTS",
    "EVIDENCE",
    "REASONING",
    "DECISION",
    "PROCEDURAL",
]

ROLE2ID = {role: i for i, role in enumerate(CANONICAL_ROLES)}
ID2ROLE = {i: role for i, role in enumerate(CANONICAL_ROLES)}


def compute_sequence_metrics(
    predictions: List[str],
    references: List[str],
    classes: List[str] = CANONICAL_ROLES,
) -> Dict[str, Any]:
    """
    Computes strict multi-class classification metrics across the 7 canonical rhetorical roles.
    """
    assert len(predictions) == len(references), "Predictions and references must have identical length"
    total_samples = len(references)

    if total_samples == 0:
        return {
            "accuracy": 0.0,
            "macro_f1": 0.0,
            "weighted_f1": 0.0,
            "per_class": {},
            "confusion_matrix": {},
        }

    # Accuracy
    correct = sum(1 for p, r in zip(predictions, references) if p == r)
    accuracy = correct / total_samples

    # Confusion Matrix: row = gold, col = pred
    conf_matrix = {gold: {pred: 0 for pred in classes} for gold in classes}
    for p, r in zip(predictions, references):
        if r in conf_matrix and p in conf_matrix[r]:
            conf_matrix[r][p] += 1

    # Per-class metrics
    per_class = {}
    f1_list = []
    weighted_f1_sum = 0.0

    gold_counts = Counter(references)
    pred_counts = Counter(predictions)

    for cls_name in classes:
        tp = conf_matrix[cls_name][cls_name]
        fp = pred_counts[cls_name] - tp
        fn = gold_counts[cls_name] - tp
        support = gold_counts[cls_name]

        precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if support == 0 else 0.0)
        recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if (tp + fp) == 0 else 0.0)
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        per_class[cls_name] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }

        # Include classes with support in macro F1, or all classes
        f1_list.append(f1)
        weighted_f1_sum += f1 * support

    macro_f1 = sum(f1_list) / len(classes) if classes else 0.0
    weighted_f1 = weighted_f1_sum / total_samples if total_samples > 0 else 0.0

    return {
        "accuracy": round(accuracy, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "total_samples": total_samples,
        "correct_predictions": correct,
        "per_class": per_class,
        "confusion_matrix": conf_matrix,
    }


def extract_misclassifications(
    example_ids: List[str],
    texts: List[str],
    predictions: List[str],
    references: List[str],
) -> List[Dict[str, Any]]:
    """Extracts qualitative misclassification cases for error analysis."""
    errors = []
    for ex_id, text, pred, gold in zip(example_ids, texts, predictions, references):
        if pred != gold:
            errors.append({
                "example_id": ex_id,
                "gold_label": gold,
                "predicted_label": pred,
                "error_type": f"CONFUSED_{gold}_AS_{pred}",
                "text_snippet": text[:200] + ("..." if len(text) > 200 else ""),
            })
    return errors

