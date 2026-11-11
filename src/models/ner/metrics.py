"""
LawLingo Entity-Level Metrics for LegalNER.

Pure Python implementation of CoNLL-style entity-level Precision, Recall, and F1.
Requires exact span boundary and label matches (strict entity evaluation).
"""

from typing import List, Set, Tuple, Dict, Any
from collections import defaultdict


def extract_entities_from_bio(tags: List[str]) -> Set[Tuple[str, int, int]]:
    """
    Extracts named entities from a sequence of BIO tags.
    Returns a set of tuples: (entity_type, start_token_idx, end_token_idx).
    end_token_idx is exclusive.
    """
    entities = set()
    current_type = None
    current_start = -1

    for i, tag in enumerate(tags):
        # Ignore special/padding tokens
        if tag in ["O", "[PAD]", "[CLS]", "[SEP]", "-100", ""]:
            if current_type is not None:
                entities.add((current_type, current_start, i))
                current_type = None
                current_start = -1
            continue

        if tag.startswith("B-"):
            if current_type is not None:
                entities.add((current_type, current_start, i))
            current_type = tag[2:]
            current_start = i
        elif tag.startswith("I-"):
            tag_type = tag[2:]
            if current_type == tag_type:
                # Contiguous span
                pass
            else:
                # Broken span or label switch
                if current_type is not None:
                    entities.add((current_type, current_start, i))
                current_type = tag_type
                current_start = i
        else:
            if current_type is not None:
                entities.add((current_type, current_start, i))
                current_type = None
                current_start = -1

    if current_type is not None:
        entities.add((current_type, current_start, len(tags)))

    return entities


def compute_entity_metrics(
    predictions: List[List[str]],
    references: List[List[str]],
) -> Dict[str, Any]:
    """
    Computes strict entity-level Precision, Recall, and F1 across all classes.

    Args:
        predictions: List of predicted BIO tag sequences.
        references: List of gold standard BIO tag sequences.

    Returns:
        Dict containing:
        - overall_precision, overall_recall, overall_f1
        - total_predicted, total_gold, true_positives
        - per_class: Dict[class_name, {precision, recall, f1, support}]
    """
    total_gold = 0
    total_pred = 0
    total_tp = 0

    class_stats = defaultdict(lambda: {"tp": 0, "pred": 0, "gold": 0})

    for pred_seq, gold_seq in zip(predictions, references):
        pred_entities = extract_entities_from_bio(pred_seq)
        gold_entities = extract_entities_from_bio(gold_seq)

        total_pred += len(pred_entities)
        total_gold += len(gold_entities)

        tp_entities = pred_entities.intersection(gold_entities)
        total_tp += len(tp_entities)

        for ent in gold_entities:
            class_stats[ent[0]]["gold"] += 1

        for ent in pred_entities:
            class_stats[ent[0]]["pred"] += 1

        for ent in tp_entities:
            class_stats[ent[0]]["tp"] += 1

    # Overall metrics
    precision = total_tp / total_pred if total_pred > 0 else (1.0 if total_gold == 0 else 0.0)
    recall = total_tp / total_gold if total_gold > 0 else (1.0 if total_pred == 0 else 0.0)
    f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

    per_class_metrics = {}
    for cls_name, stats in class_stats.items():
        c_tp = stats["tp"]
        c_pred = stats["pred"]
        c_gold = stats["gold"]
        c_p = c_tp / c_pred if c_pred > 0 else (1.0 if c_gold == 0 else 0.0)
        c_r = c_tp / c_gold if c_gold > 0 else (1.0 if c_pred == 0 else 0.0)
        c_f1 = (2 * c_p * c_r) / (c_p + c_r) if (c_p + c_r) > 0 else 0.0

        per_class_metrics[cls_name] = {
            "precision": round(c_p, 4),
            "recall": round(c_r, 4),
            "f1": round(c_f1, 4),
            "support": c_gold,
        }

    # Macro-averaged F1 across classes with support > 0
    active_f1s = [m["f1"] for m in per_class_metrics.values() if m["support"] > 0]
    macro_f1 = round(sum(active_f1s) / len(active_f1s), 4) if active_f1s else 0.0

    return {
        "overall_precision": round(precision, 4),
        "overall_recall": round(recall, 4),
        "overall_f1": round(f1, 4),
        "macro_f1": macro_f1,
        "true_positives": total_tp,
        "total_predicted": total_pred,
        "total_gold": total_gold,
        "per_class": per_class_metrics,
    }

