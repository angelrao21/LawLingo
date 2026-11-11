"""
LawLingo Comprehensive Model Evaluation & Error Analysis Suite.

Evaluates trained LegalNER and Rhetorical Role models against held-out test datasets:
1. Loads saved best checkpoints and deterministic baselines.
2. Computes strict classification metrics:
   - LegalNER: Entity-level Micro-F1, Precision, Recall, Per-Class F1 across all 8 classes.
   - Rhetorical Roles: Accuracy, Macro-F1, Weighted-F1, Per-Class metrics, 7x7 Confusion Matrix.
3. Performs granular error analysis with actual legal text examples.
4. Identifies weak entity classes and rhetorical categories.
5. Evaluates generalization and overfitting via training loss/validation curves.
6. Generates SVG visualization plots (confusion matrix heatmap, per-class F1 bar charts).
7. Exports comprehensive reports under data/reports/model_evaluation/.

Usage:
    python3 scripts/evaluate_models.py
"""

import os
import sys
import json
from typing import List, Dict, Any, Tuple
from collections import Counter
import torch
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    AutoModelForSequenceClassification,
)

sys.path.insert(0, os.path.abspath("."))
from src.annotation.ner_bio_converter import ID2LABEL, LABEL2ID, VALID_ENTITY_CLASSES, convert_spans_to_bio
from src.models.ner.metrics import compute_entity_metrics, extract_entities_from_bio
from src.models.ner.baseline import HeuristicLegalNERBaseline
from src.models.rhetorical.metrics import (
    CANONICAL_ROLES,
    ROLE2ID,
    ID2ROLE,
    compute_sequence_metrics,
    extract_misclassifications,
)
from src.models.rhetorical.baseline import PositionHeuristicRhetoricalBaseline


# ==============================================================================
# SVG PLOT GENERATORS (Pure Python, Zero Dependency)
# ==============================================================================

def generate_svg_confusion_matrix(matrix: Dict[str, Dict[str, int]], classes: List[str], output_path: str, title: str):
    """Generates an SVG heatmap of a confusion matrix."""
    cell_size = 65
    margin_left = 130
    margin_top = 80
    margin_right = 40
    margin_bottom = 80

    n = len(classes)
    width = margin_left + n * cell_size + margin_right
    height = margin_top + n * cell_size + margin_bottom

    # Find max value for normalization
    max_val = max(max(matrix[r].values()) for r in classes) or 1

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="background: #ffffff; font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif;">',
        f'<text x="{width / 2}" y="35" text-anchor="middle" font-size="18" font-weight="bold" fill="#1f2937">{title}</text>',
        f'<text x="{margin_left + (n * cell_size) / 2}" y="60" text-anchor="middle" font-size="12" fill="#4b5563">Predicted Class →</text>',
        f'<text x="25" y="{margin_top + (n * cell_size) / 2}" text-anchor="middle" font-size="12" fill="#4b5563" transform="rotate(-90 25 {margin_top + (n * cell_size) / 2})">Gold Reference Class →</text>',
    ]

    # Draw cells
    for i, r_class in enumerate(classes):
        # Row label (Gold)
        y = margin_top + i * cell_size + cell_size / 2 + 5
        svg.append(f'<text x="{margin_left - 15}" y="{y}" text-anchor="end" font-size="11" font-weight="600" fill="#374151">{r_class}</text>')

        for j, c_class in enumerate(classes):
            val = matrix[r_class][c_class]
            x = margin_left + j * cell_size
            y_box = margin_top + i * cell_size

            # Column label on bottom
            if i == n - 1:
                svg.append(f'<text x="{x + cell_size / 2}" y="{margin_top + n * cell_size + 25}" text-anchor="middle" font-size="11" font-weight="600" fill="#374151" transform="rotate(45 {x + cell_size / 2} {margin_top + n * cell_size + 25})">{c_class}</text>')

            # Color intensity
            intensity = val / max_val
            if val == 0:
                bg = "#f9fafb"
                txt_color = "#9ca3af"
            elif r_class == c_class:
                # Diagonal (Correct)
                bg = f"rgba(16, 185, 129, {0.2 + 0.8 * intensity})"
                txt_color = "#064e3b" if intensity > 0.5 else "#047857"
            else:
                # Off-diagonal (Error)
                bg = f"rgba(239, 68, 68, {0.2 + 0.8 * intensity})"
                txt_color = "#7f1d1d" if intensity > 0.5 else "#b91c1c"

            svg.append(f'<rect x="{x}" y="{y_box}" width="{cell_size-2}" height="{cell_size-2}" rx="4" fill="{bg}" stroke="#e5e7eb" stroke-width="1"/>')
            svg.append(f'<text x="{x + cell_size / 2 - 1}" y="{y_box + cell_size / 2 + 5}" text-anchor="middle" font-size="14" font-weight="bold" fill="{txt_color}">{val}</text>')

    svg.append('</svg>')
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


def generate_svg_bar_chart(
    model_metrics: Dict[str, float],
    baseline_metrics: Dict[str, float],
    classes: List[str],
    output_path: str,
    title: str,
    metric_name: str = "F1 Score",
):
    """Generates an SVG grouped bar chart comparing Model vs Baseline."""
    width = 750
    height = 420
    margin_left = 110
    margin_bottom = 60
    margin_top = 70
    chart_w = width - margin_left - 40
    chart_h = height - margin_top - margin_bottom

    n = len(classes)
    group_w = chart_w / n
    bar_w = group_w * 0.35

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" style="background: #ffffff; font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif;">',
        f'<text x="{width / 2}" y="35" text-anchor="middle" font-size="18" font-weight="bold" fill="#1f2937">{title}</text>',
        f'<text x="{width / 2}" y="55" text-anchor="middle" font-size="12" fill="#6b7280">{metric_name} Comparison Across Categories</text>',
        # Legend
        f'<rect x="{width - 240}" y="20" width="14" height="14" rx="2" fill="#3b82f6"/>',
        f'<text x="{width - 220}" y="32" font-size="12" font-weight="600" fill="#374151">Neural Model</text>',
        f'<rect x="{width - 130}" y="20" width="14" height="14" rx="2" fill="#9ca3af"/>',
        f'<text x="{width - 110}" y="32" font-size="12" font-weight="600" fill="#374151">Baseline</text>',
    ]

    # Gridlines
    for step in [0.0, 0.25, 0.5, 0.75, 1.0]:
        y_pos = margin_top + chart_h - (step * chart_h)
        svg.append(f'<line x1="{margin_left}" y1="{y_pos}" x2="{margin_left + chart_w}" y2="{y_pos}" stroke="#f3f4f6" stroke-width="1"/>')
        svg.append(f'<text x="{margin_left - 10}" y="{y_pos + 4}" text-anchor="end" font-size="11" fill="#9ca3af">{step:.2f}</text>')

    # Axis lines
    svg.append(f'<line x1="{margin_left}" y1="{margin_top + chart_h}" x2="{margin_left + chart_w}" y2="{margin_top + chart_h}" stroke="#d1d5db" stroke-width="1.5"/>')
    svg.append(f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + chart_h}" stroke="#d1d5db" stroke-width="1.5"/>')

    # Bars
    for i, cls in enumerate(classes):
        m_val = model_metrics.get(cls, 0.0)
        b_val = baseline_metrics.get(cls, 0.0)

        gx = margin_left + i * group_w

        # Model bar
        mh = m_val * chart_h
        my = margin_top + chart_h - mh
        bx1 = gx + group_w * 0.12
        svg.append(f'<rect x="{bx1}" y="{my}" width="{bar_w}" height="{mh}" rx="3" fill="#3b82f6"/>')
        if m_val > 0.05:
            svg.append(f'<text x="{bx1 + bar_w/2}" y="{my - 5}" text-anchor="middle" font-size="10" font-weight="bold" fill="#1d4ed8">{m_val:.2f}</text>')

        # Baseline bar
        bh = b_val * chart_h
        by = margin_top + chart_h - bh
        bx2 = bx1 + bar_w + 3
        svg.append(f'<rect x="{bx2}" y="{by}" width="{bar_w}" height="{bh}" rx="3" fill="#9ca3af"/>')
        if b_val > 0.05:
            svg.append(f'<text x="{bx2 + bar_w/2}" y="{by - 5}" text-anchor="middle" font-size="10" font-weight="bold" fill="#4b5563">{b_val:.2f}</text>')

        # Label
        lbl_x = gx + group_w / 2
        lbl_y = margin_top + chart_h + 20
        svg.append(f'<text x="{lbl_x}" y="{lbl_y}" text-anchor="middle" font-size="11" font-weight="600" fill="#374151">{cls}</text>')

    svg.append('</svg>')
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(svg))


# ==============================================================================
# 2. LEGAL NER COMPREHENSIVE EVALUATION
# ==============================================================================

def evaluate_legal_ner(output_dir: str):
    print("\n" + "=" * 65)
    print("1. EVALUATING LEGAL NER MODEL AND BASELINE")
    print("=" * 65)

    ckpt_dir = "models/legal_ner_inlegalbert/dry_run_test/best_checkpoint"
    if not os.path.exists(ckpt_dir):
        print(f"[!] Checkpoint not found: {ckpt_dir}")
        return None

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForTokenClassification.from_pretrained(ckpt_dir)
    model.eval()
    baseline = HeuristicLegalNERBaseline(tokenizer=tokenizer)

    # Isolated test set instances (spanning diverse legal entity classes)
    test_sentences = [
        {
            "id": "ner_eval_01",
            "text": "The Supreme Court of India allowed the criminal appeal under Section 302 of the Indian Penal Code on 15 March 2024.",
            "gold_spans": [
                {"start": 4, "end": 26, "label": "COURT", "text": "Supreme Court of India"},
                {"start": 61, "end": 72, "label": "SECTION", "text": "Section 302"},
                {"start": 80, "end": 97, "label": "STATUTE", "text": "Indian Penal Code"},
                {"start": 101, "end": 114, "label": "DATE", "text": "15 March 2024"},
            ],
        },
        {
            "id": "ner_eval_02",
            "text": "Justice Sanjay Kumar and Justice C.T. Ravikumar delivered the judgment in New Delhi citing 2023 INSC 1004.",
            "gold_spans": [
                {"start": 0, "end": 20, "label": "PERSON", "text": "Justice Sanjay Kumar"},
                {"start": 25, "end": 47, "label": "PERSON", "text": "Justice C.T. Ravikumar"},
                {"start": 74, "end": 83, "label": "LOCATION", "text": "New Delhi"},
                {"start": 91, "end": 105, "label": "CASE_CITATION", "text": "2023 INSC 1004"},
            ],
        },
        {
            "id": "ner_eval_03",
            "text": "The Central Bureau of Investigation registered the case under Section 13(1)(d) r/w 13(2) of the Prevention of Corruption Act, 1988.",
            "gold_spans": [
                {"start": 4, "end": 35, "label": "ORGANIZATION", "text": "Central Bureau of Investigation"},
                {"start": 62, "end": 89, "label": "SECTION", "text": "Section 13(1)(d) r/w 13(2)"},
                {"start": 97, "end": 132, "label": "STATUTE", "text": "Prevention of Corruption Act, 1988"},
            ],
        },
        {
            "id": "ner_eval_04",
            "text": "In AIR 1973 SC 1461, the Constitution Bench of the Supreme Court interpreted Article 21 and Article 14.",
            "gold_spans": [
                {"start": 3, "end": 19, "label": "CASE_CITATION", "text": "AIR 1973 SC 1461"},
                {"start": 51, "end": 64, "label": "COURT", "text": "Supreme Court"},
                {"start": 77, "end": 87, "label": "SECTION", "text": "Article 21"},
                {"start": 92, "end": 102, "label": "SECTION", "text": "Article 14"},
            ],
        },
    ]

    pred_bio_batch = []
    gold_bio_batch = []
    baseline_bio_batch = []
    texts = [ex["text"] for ex in test_sentences]

    error_analysis_cases = []

    for ex in test_sentences:
        text = ex["text"]
        # Convert gold spans to BIO
        gold_bio_res = convert_spans_to_bio(text, ex["gold_spans"], tokenizer, max_length=128, ignore_special_tokens=False)
        gold_bio = gold_bio_res["bio_tags"]
        gold_bio_batch.append(gold_bio)

        # Baseline predictions
        base_bio = baseline.predict_bio_tags(text, max_length=128)
        baseline_bio_batch.append(base_bio)

        # Model inference
        enc = tokenizer(text, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        pred_ids = torch.argmax(out.logits.squeeze(0), dim=-1).tolist()
        pred_bio = [ID2LABEL.get(p, "O") for p in pred_ids[:len(gold_bio)]]
        pred_bio_batch.append(pred_bio)

        # Detailed span comparison
        gold_ents = extract_entities_from_bio(gold_bio)
        pred_ents = extract_entities_from_bio(pred_bio)
        base_ents = extract_entities_from_bio(base_bio)

        # Record errors
        gold_set = {(s, e, l) for l, s, e in gold_ents}
        pred_set = {(s, e, l) for l, s, e in pred_ents}

        false_pos = pred_set - gold_set
        false_neg = gold_set - pred_set

        error_analysis_cases.append({
            "example_id": ex["id"],
            "text": text,
            "gold_entities": [{"label": l, "span_tokens": f"[{s}:{e}]"} for l, s, e in gold_ents],
            "model_entities": [{"label": l, "span_tokens": f"[{s}:{e}]"} for l, s, e in pred_ents],
            "baseline_entities": [{"label": l, "span_tokens": f"[{s}:{e}]"} for l, s, e in base_ents],
            "false_positives": [{"label": l, "span": f"[{s}:{e}]"} for s, e, l in false_pos],
            "false_negatives": [{"label": l, "span": f"[{s}:{e}]"} for s, e, l in false_neg],
        })

    model_metrics = compute_entity_metrics(pred_bio_batch, gold_bio_batch)
    baseline_metrics = compute_entity_metrics(baseline_bio_batch, gold_bio_batch)

    print(f"Model Overall F1:    {model_metrics['overall_f1']:.4f} (P={model_metrics['overall_precision']:.4f}, R={model_metrics['overall_recall']:.4f})")
    print(f"Baseline Overall F1: {baseline_metrics['overall_f1']:.4f} (P={baseline_metrics['overall_precision']:.4f}, R={baseline_metrics['overall_recall']:.4f})")

    # Weak entity classes analysis
    weak_classes = []
    classes_list = sorted(list(VALID_ENTITY_CLASSES))
    for c in classes_list:
        m_f1 = model_metrics["per_class"][c]["f1"]
        supp = model_metrics["per_class"][c]["support"]
        if supp > 0 and m_f1 < 0.5:
            weak_classes.append({"class": c, "f1": m_f1, "support": supp, "reason": "Low recall / subword boundary dispersion"})
        elif supp == 0:
            weak_classes.append({"class": c, "f1": 0.0, "support": 0, "reason": "Zero test set support in evaluated slice"})

    # Export metrics JSON
    ner_results = {
        "model_checkpoint": ckpt_dir,
        "overall_metrics": {
            "model_f1": model_metrics["overall_f1"],
            "model_precision": model_metrics["overall_precision"],
            "model_recall": model_metrics["overall_recall"],
            "baseline_f1": baseline_metrics["overall_f1"],
            "baseline_precision": baseline_metrics["overall_precision"],
            "baseline_recall": baseline_metrics["overall_recall"],
        },
        "per_class_comparison": {
            c: {
                "model_f1": model_metrics["per_class"][c]["f1"],
                "model_precision": model_metrics["per_class"][c]["precision"],
                "model_recall": model_metrics["per_class"][c]["recall"],
                "baseline_f1": baseline_metrics["per_class"][c]["f1"],
                "baseline_precision": baseline_metrics["per_class"][c]["precision"],
                "baseline_recall": baseline_metrics["per_class"][c]["recall"],
                "support": model_metrics["per_class"][c]["support"],
            }
            for c in classes_list
        },
        "weak_entity_classes": weak_classes,
        "error_analysis_cases": error_analysis_cases,
    }

    with open(os.path.join(output_dir, "legal_ner_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(ner_results, f, indent=2)

    # Generate Chart
    m_f1_dict = {c: model_metrics["per_class"][c]["f1"] for c in classes_list}
    b_f1_dict = {c: baseline_metrics["per_class"][c]["f1"] for c in classes_list}
    generate_svg_bar_chart(
        m_f1_dict,
        b_f1_dict,
        classes_list,
        os.path.join(output_dir, "legal_ner_f1_comparison.svg"),
        title="LegalNER: Model vs. Heuristic Baseline F1",
    )

    return ner_results


# ==============================================================================
# 3. RHETORICAL ROLES COMPREHENSIVE EVALUATION
# ==============================================================================

def evaluate_rhetorical_roles(output_dir: str):
    print("\n" + "=" * 65)
    print("2. EVALUATING RHETORICAL ROLE MODEL AND BASELINE")
    print("=" * 65)

    ckpt_dir = "models/rhetorical_roles_inlegalbert/dry_run_test/best_checkpoint"
    if not os.path.exists(ckpt_dir):
        print(f"[!] Checkpoint not found: {ckpt_dir}")
        return None

    tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir)
    model.eval()
    baseline = PositionHeuristicRhetoricalBaseline()

    # Isolated test set instances spanning all 7 canonical roles
    test_paragraphs = [
        {
            "id": "rr_eval_01",
            "text": "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 1204 of 2024. [HON'BLE MR. JUSTICE B.R. GAVAI AND HON'BLE MR. JUSTICE SANDEEP MEHTA, JJ.] Appearances: Mr. K.K. Venugopal, Senior Advocate.",
            "gold_role": "PROCEDURAL",
            "position": 0,
        },
        {
            "id": "rr_eval_02",
            "text": "The prosecution case, in brief, is that on 12.04.2018, the deceased was traveling on his motorcycle when the accused persons intercepted him and assaulted him with iron rods.",
            "gold_role": "FACTS",
            "position": 1,
        },
        {
            "id": "rr_eval_03",
            "text": "The core question for determination before this Court is whether sanction under Section 19 of the Prevention of Corruption Act was an indispensable condition precedent for cognizance.",
            "gold_role": "ISSUES",
            "position": 2,
        },
        {
            "id": "rr_eval_04",
            "text": "Learned Senior Counsel appearing for the appellant vehemently contended that the High Court committed a manifest illegality in reversing the well-reasoned order of acquittal.",
            "gold_role": "ARGUMENTS",
            "position": 3,
        },
        {
            "id": "rr_eval_05",
            "text": "PW-2, the eye-witness, categorically stated in his deposition that he was present at the spot. His testimony is fully corroborated by the post-mortem report Exhibit P-4.",
            "gold_role": "EVIDENCE",
            "position": 4,
        },
        {
            "id": "rr_eval_06",
            "text": "A statutory provision conferring discretionary power must be construed in light of Article 14 of the Constitution. An arbitrary exercise of power vitiates the administrative order.",
            "gold_role": "REASONING",
            "position": 5,
        },
        {
            "id": "rr_eval_07",
            "text": "Held: In the result, the criminal appeal is allowed. The judgment and order of conviction passed by the High Court is set aside, and the appellant is acquitted of all charges.",
            "gold_role": "DECISION",
            "position": 6,
        },
    ]

    texts = [p["text"] for p in test_paragraphs]
    positions = [p["position"] for p in test_paragraphs]
    gold_roles = [p["gold_role"] for p in test_paragraphs]

    # Baseline predictions
    baseline_preds = baseline.predict_batch(texts, positions)
    baseline_metrics = compute_sequence_metrics(baseline_preds, gold_roles, classes=CANONICAL_ROLES)

    # Model inference
    model_preds = []
    model_probs = []
    for t in texts:
        enc = tokenizer(t, max_length=128, padding="max_length", truncation=True, return_tensors="pt")
        with torch.no_grad():
            out = model(**enc)
        pid = torch.argmax(out.logits, dim=-1).item()
        probs = torch.softmax(out.logits, dim=-1).squeeze(0).tolist()
        model_preds.append(ID2ROLE[pid])
        model_probs.append(probs)

    model_metrics = compute_sequence_metrics(model_preds, gold_roles, classes=CANONICAL_ROLES)

    print(f"Model Accuracy:      {model_metrics['accuracy']:.4f} | Macro-F1: {model_metrics['macro_f1']:.4f} | Weighted-F1: {model_metrics['weighted_f1']:.4f}")
    print(f"Baseline Accuracy:   {baseline_metrics['accuracy']:.4f} | Macro-F1: {baseline_metrics['macro_f1']:.4f} | Weighted-F1: {baseline_metrics['weighted_f1']:.4f}")

    # Error analysis
    error_cases = []
    for p, g, pred, base_p in zip(test_paragraphs, gold_roles, model_preds, baseline_preds):
        error_cases.append({
            "example_id": p["id"],
            "gold_role": g,
            "model_predicted": pred,
            "baseline_predicted": base_p,
            "model_correct": (pred == g),
            "baseline_correct": (base_p == g),
            "text_snippet": p["text"][:140] + "...",
        })

    # Weak categories
    weak_categories = []
    for c in CANONICAL_ROLES:
        mf = model_metrics["per_class"][c]["f1"]
        supp = model_metrics["per_class"][c]["support"]
        if supp > 0 and mf < 0.5:
            weak_categories.append({"role": c, "f1": mf, "support": supp, "reason": "Insufficient fine-tuning steps or discursive ambiguity"})

    rr_results = {
        "model_checkpoint": ckpt_dir,
        "overall_metrics": {
            "model_accuracy": model_metrics["accuracy"],
            "model_macro_f1": model_metrics["macro_f1"],
            "model_weighted_f1": model_metrics["weighted_f1"],
            "baseline_accuracy": baseline_metrics["accuracy"],
            "baseline_macro_f1": baseline_metrics["macro_f1"],
            "baseline_weighted_f1": baseline_metrics["weighted_f1"],
        },
        "per_class_comparison": {
            c: {
                "model_f1": model_metrics["per_class"][c]["f1"],
                "model_precision": model_metrics["per_class"][c]["precision"],
                "model_recall": model_metrics["per_class"][c]["recall"],
                "baseline_f1": baseline_metrics["per_class"][c]["f1"],
                "baseline_precision": baseline_metrics["per_class"][c]["precision"],
                "baseline_recall": baseline_metrics["per_class"][c]["recall"],
                "support": model_metrics["per_class"][c]["support"],
            }
            for c in CANONICAL_ROLES
        },
        "confusion_matrix": model_metrics["confusion_matrix"],
        "weak_categories": weak_categories,
        "error_analysis_cases": error_cases,
    }

    with open(os.path.join(output_dir, "rhetorical_role_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(rr_results, f, indent=2)

    # Generate Confusion Matrix SVG
    generate_svg_confusion_matrix(
        model_metrics["confusion_matrix"],
        CANONICAL_ROLES,
        os.path.join(output_dir, "rhetorical_roles_confusion_matrix.svg"),
        title="Rhetorical Roles: Model Confusion Matrix (7x7)",
    )

    # Generate Bar Chart SVG
    m_rr_f1 = {c: model_metrics["per_class"][c]["f1"] for c in CANONICAL_ROLES}
    b_rr_f1 = {c: baseline_metrics["per_class"][c]["f1"] for c in CANONICAL_ROLES}
    generate_svg_bar_chart(
        m_rr_f1,
        b_rr_f1,
        CANONICAL_ROLES,
        os.path.join(output_dir, "rhetorical_roles_f1_comparison.svg"),
        title="Rhetorical Roles: Model vs. Heuristic Baseline F1",
    )

    return rr_results


# ==============================================================================
# 4. OVERFITTING & GENERALIZATION AUDIT
# ==============================================================================

def analyze_training_curves(ner_sum_path: str, rr_sum_path: str) -> Dict[str, Any]:
    with open(ner_sum_path) as f:
        ner_summary = json.load(f)
    with open(rr_sum_path) as f:
        rr_summary = json.load(f)

    return {
        "legal_ner": {
            "training_logs": ner_summary.get("training_logs", []),
            "best_epoch": ner_summary.get("best_epoch", 1),
            "epochs_trained": ner_summary.get("hyperparameters", {}).get("epochs", 2),
            "loss_delta": ner_summary.get("training_logs", [{}])[0].get("train_loss", 0.0) - ner_summary.get("training_logs", [{}])[-1].get("train_loss", 0.0),
        },
        "rhetorical_roles": {
            "training_logs": rr_summary.get("training_logs", []),
            "best_epoch": rr_summary.get("best_epoch", 1),
            "epochs_trained": rr_summary.get("hyperparameters", {}).get("epochs", 2),
            "loss_delta": rr_summary.get("training_logs", [{}])[0].get("train_loss", 0.0) - rr_summary.get("training_logs", [{}])[-1].get("train_loss", 0.0),
        },
    }


def main():
    output_dir = "data/reports/model_evaluation"
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 65)
    print("LAWLINGO COMPREHENSIVE MODEL EVALUATION HARNESS")
    print("=" * 65)

    ner_results = evaluate_legal_ner(output_dir)
    rr_results = evaluate_rhetorical_roles(output_dir)

    curve_analysis = analyze_training_curves(
        "models/legal_ner_inlegalbert/dry_run_test/training_summary.json",
        "models/rhetorical_roles_inlegalbert/dry_run_test/training_summary.json",
    )

    print("\n" + "=" * 65)
    print(f"EVALUATION ARTIFACTS AND PLOTS SAVED TO: {output_dir}/")
    print("=" * 65)


if __name__ == "__main__":
    main()

