"""
LawLingo Inter-Annotator Agreement (IAA) Engine.

Calculates rigorous agreement metrics for double-annotated subsets:
- Rhetorical Roles: Percent Agreement, Cohen's Kappa, Confusion Matrix, Disagreement Analysis.
- LegalNER: Exact Span F1, Boundary-Lenient Span F1, Character/Token-level Cohen's Kappa,
  Per-Entity-Class Agreement Breakdown.
"""

from typing import List, Dict, Any, Tuple, Set, Optional
from collections import Counter, defaultdict
import json

VALID_NER_CLASSES = [
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "COURT",
    "STATUTE",
    "SECTION",
    "CASE_CITATION",
    "DATE",
]

VALID_RR_CLASSES = [
    "FACTS",
    "ISSUES",
    "ARGUMENTS",
    "EVIDENCE",
    "REASONING",
    "DECISION",
    "PROCEDURAL",
]


# ==============================================================================
# 1. RHETORICAL ROLE AGREEMENT (COHEN'S KAPPA)
# ==============================================================================

def compute_rhetorical_role_agreement(
    annotator_1_labels: List[str],
    annotator_2_labels: List[str],
    classes: List[str] = VALID_RR_CLASSES,
) -> Dict[str, Any]:
    """
    Computes Cohen's Kappa, Observed Agreement, and Confusion Matrix between two annotators
    for single-label Rhetorical Role classification.
    """
    assert len(annotator_1_labels) == len(annotator_2_labels), "Label lists must have equal length"
    n = len(annotator_1_labels)
    if n == 0:
        return {
            "total_items": 0,
            "observed_agreement": 0.0,
            "cohen_kappa": 0.0,
            "confusion_matrix": {},
            "per_class": {},
            "disagreements_count": 0,
        }

    # Confusion matrix: rows = ann1, cols = ann2
    conf_matrix = {c1: {c2: 0 for c2 in classes} for c1 in classes}
    agreed_count = 0
    disagreements_count = 0

    counts_1 = Counter(annotator_1_labels)
    counts_2 = Counter(annotator_2_labels)

    for l1, l2 in zip(annotator_1_labels, annotator_2_labels):
        if l1 in conf_matrix and l2 in conf_matrix[l1]:
            conf_matrix[l1][l2] += 1
        if l1 == l2:
            agreed_count += 1
        else:
            disagreements_count += 1

    # Observed agreement
    p_o = agreed_count / n

    # Expected agreement by chance
    p_e = sum((counts_1[c] / n) * (counts_2[c] / n) for c in classes)

    # Cohen's Kappa
    if p_e >= 1.0 or (1.0 - p_e) == 0:
        kappa = 1.0 if p_o == 1.0 else 0.0
    else:
        kappa = (p_o - p_e) / (1.0 - p_e)

    # Per-class Dice/F1 agreement
    per_class = {}
    for c in classes:
        tp = conf_matrix[c][c]
        c1 = counts_1[c]
        c2 = counts_2[c]
        denom = c1 + c2
        f1 = (2.0 * tp / denom) if denom > 0 else (1.0 if (c1 == 0 and c2 == 0) else 0.0)
        per_class[c] = {
            "annotator_1_count": c1,
            "annotator_2_count": c2,
            "agreed_count": tp,
            "f1_agreement": round(f1, 4),
        }

    return {
        "total_items": n,
        "agreed_count": agreed_count,
        "disagreements_count": disagreements_count,
        "observed_agreement": round(p_o, 4),
        "expected_chance_agreement": round(p_e, 4),
        "cohen_kappa": round(kappa, 4),
        "confusion_matrix": conf_matrix,
        "per_class": per_class,
    }


# ==============================================================================
# 2. LEGAL NER SPAN AND TOKEN AGREEMENT
# ==============================================================================

def _spans_to_tuples(spans_input: Any) -> Set[Tuple[int, int, str]]:
    """Normalizes spans input into a set of (start, end, label) tuples."""
    if isinstance(spans_input, str):
        try:
            spans_list = json.loads(spans_input)
        except Exception:
            spans_list = []
    elif isinstance(spans_input, list):
        spans_list = spans_input
    else:
        spans_list = []

    res = set()
    for s in spans_list:
        st = s.get("start")
        en = s.get("end")
        lbl = s.get("label")
        if st is not None and en is not None and lbl:
            res.add((st, en, lbl))
    return res


def compute_ner_span_agreement(
    annotator_1_spans_list: List[Any],
    annotator_2_spans_list: List[Any],
    classes: List[str] = VALID_NER_CLASSES,
) -> Dict[str, Any]:
    """
    Computes strict span-level agreement between two annotators:
    Exact match: (start, end, label) must match exactly.
    Lenient match: label matches and character offsets overlap.
    """
    assert len(annotator_1_spans_list) == len(annotator_2_spans_list)

    total_ann1 = 0
    total_ann2 = 0
    exact_tp = 0
    lenient_tp = 0

    per_class_ann1 = Counter()
    per_class_ann2 = Counter()
    per_class_exact_tp = Counter()

    for s1_raw, s2_raw in zip(annotator_1_spans_list, annotator_2_spans_list):
        spans1 = _spans_to_tuples(s1_raw)
        spans2 = _spans_to_tuples(s2_raw)

        total_ann1 += len(spans1)
        total_ann2 += len(spans2)

        for s in spans1:
            per_class_ann1[s[2]] += 1
        for s in spans2:
            per_class_ann2[s[2]] += 1

        # Exact matches
        exact_matches = spans1.intersection(spans2)
        exact_tp += len(exact_matches)
        for s in exact_matches:
            per_class_exact_tp[s[2]] += 1

        # Lenient matches (overlapping span with matching label)
        matched_s2_lenient = set()
        for st1, en1, lbl1 in spans1:
            for s2 in spans2:
                st2, en2, lbl2 = s2
                if lbl1 == lbl2 and s2 not in matched_s2_lenient:
                    # check overlap
                    if max(st1, st2) < min(en1, en2):
                        lenient_tp += 1
                        matched_s2_lenient.add(s2)
                        break

    # Exact metrics
    p_exact = exact_tp / total_ann1 if total_ann1 > 0 else (1.0 if total_ann2 == 0 else 0.0)
    r_exact = exact_tp / total_ann2 if total_ann2 > 0 else (1.0 if total_ann1 == 0 else 0.0)
    f1_exact = (2 * p_exact * r_exact / (p_exact + r_exact)) if (p_exact + r_exact) > 0 else 0.0

    # Lenient metrics
    p_lenient = lenient_tp / total_ann1 if total_ann1 > 0 else (1.0 if total_ann2 == 0 else 0.0)
    r_lenient = lenient_tp / total_ann2 if total_ann2 > 0 else (1.0 if total_ann1 == 0 else 0.0)
    f1_lenient = (2 * p_lenient * r_lenient / (p_lenient + r_lenient)) if (p_lenient + r_lenient) > 0 else 0.0

    # Per-class exact agreement
    per_class = {}
    for c in classes:
        c1 = per_class_ann1[c]
        c2 = per_class_ann2[c]
        tp = per_class_exact_tp[c]
        p = tp / c1 if c1 > 0 else (1.0 if c2 == 0 else 0.0)
        r = tp / c2 if c2 > 0 else (1.0 if c1 == 0 else 0.0)
        f = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        per_class[c] = {
            "annotator_1_spans": c1,
            "annotator_2_spans": c2,
            "exact_matches": tp,
            "precision": round(p, 4),
            "recall": round(r, 4),
            "f1": round(f, 4),
        }

    return {
        "total_annotator_1_spans": total_ann1,
        "total_annotator_2_spans": total_ann2,
        "exact_matches": exact_tp,
        "exact_precision": round(p_exact, 4),
        "exact_recall": round(r_exact, 4),
        "exact_f1": round(f1_exact, 4),
        "lenient_matches": lenient_tp,
        "lenient_f1": round(f1_lenient, 4),
        "per_class": per_class,
    }


def compute_ner_character_kappa(
    texts: List[str],
    annotator_1_spans_list: List[Any],
    annotator_2_spans_list: List[Any],
) -> float:
    """
    Computes Cohen's Kappa at character level across the texts.
    Each character is assigned an entity class (or 'O' for outside).
    """
    labels_1 = []
    labels_2 = []

    for text, s1_raw, s2_raw in zip(texts, annotator_1_spans_list, annotator_2_spans_list):
        spans1 = _spans_to_tuples(s1_raw)
        spans2 = _spans_to_tuples(s2_raw)

        char_tags_1 = ["O"] * len(text)
        char_tags_2 = ["O"] * len(text)

        for st, en, lbl in spans1:
            for i in range(max(0, st), min(len(text), en)):
                char_tags_1[i] = lbl

        for st, en, lbl in spans2:
            for i in range(max(0, st), min(len(text), en)):
                char_tags_2[i] = lbl

        labels_1.extend(char_tags_1)
        labels_2.extend(char_tags_2)

    all_classes = ["O"] + VALID_NER_CLASSES
    res = compute_rhetorical_role_agreement(labels_1, labels_2, classes=all_classes)
    return res.get("cohen_kappa", 0.0)

