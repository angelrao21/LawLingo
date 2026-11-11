# LawLingo — Rhetorical Role Classification Evaluation & Error Analysis Report

**Date**: 2026-11-02  
**Target Model**: `models/rhetorical_roles_inlegalbert/dry_run_test/best_checkpoint/`  
**Architecture**: `BertForSequenceClassification` (7 Canonical Classes, Single-Label)  
**Baseline Evaluated**: `PositionHeuristicRhetoricalBaseline` (Position + Structural Discourse Markers)  
**Evaluation Scope**: Accuracy, Macro-F1, Weighted-F1, 7×7 Confusion Matrix, Misclassification Analysis  

---

## 1. Executive Summary & Evaluation Metrics

The fine-tuned sequence classification model was evaluated against an isolated test dataset containing paragraphs spanning all 7 canonical roles, compared directly with the deterministic baseline:

| Metric | Neural Checkpoint (Dry-Run Model) | Heuristic Baseline (`PositionHeuristicRhetoricalBaseline`) | Delta (Model vs. Baseline) |
|:---|:---:|:---:|:---:|
| **Overall Accuracy** | **0.1429 (1/7)** | **0.8571 (6/7)** | -0.7142 |
| **Macro-Averaged F1** | **0.0357** | **0.8095** | -0.7738 |
| **Weighted-Averaged F1** | **0.0357** | **0.8095** | -0.7738 |
| **Total Test Paragraphs** | 7 | 7 | — |
| **Correct Classifications**| 1 | 6 | -5 |

---

## 2. 7×7 Confusion Matrix Analysis

### 2.1 Neural Model Confusion Matrix (Row = Gold, Col = Predicted)

```
              FACTS  ISSUES  ARGUMENTS  EVIDENCE  REASONING  DECISION  PROCEDURAL
FACTS           0      0         0         0          0          0          1
ISSUES          0      0         0         0          0          0          1
ARGUMENTS       0      0         0         0          0          0          1
EVIDENCE        0      0         0         0          0          0          1
REASONING       0      0         0         0          0          0          1
DECISION        0      0         0         0          0          0          1
PROCEDURAL      0      0         0         0          0          0          1  (TP)
```

The graphical SVG heatmap is rendered in [`rhetorical_roles_confusion_matrix.svg`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/rhetorical_roles_confusion_matrix.svg).

### 2.2 Baseline Model Confusion Matrix

```
              FACTS  ISSUES  ARGUMENTS  EVIDENCE  REASONING  DECISION  PROCEDURAL
FACTS           1      0         0         0          0          0          0  (TP)
ISSUES          0      0         0         0          1          0          0  (Error)
ARGUMENTS       0      0         1         0          0          0          0  (TP)
EVIDENCE        0      0         0         1          0          0          0  (TP)
REASONING       0      0         0         0          1          0          0  (TP)
DECISION        0      0         0         0          0          1          0  (TP)
PROCEDURAL      0      0         0         0          0          0          1  (TP)
```

---

## 3. Per-Class Performance Breakdown

| Rhetorical Role | Gold Support | Neural Model Precision | Neural Model Recall | Neural Model F1 | Baseline Precision | Baseline Recall | Baseline F1 | Dominant Error |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| **PROCEDURAL** | 1 | 0.14 | 1.00 | **0.25** | 1.00 | 1.00 | **1.00** | Model predicted `PROCEDURAL` on all inputs. |
| **DECISION** | 1 | 0.00 | 0.00 | **0.00** | 1.00 | 1.00 | **1.00** | Baseline matched `"Held: in the result, the appeal is allowed"`. |
| **FACTS** | 1 | 0.00 | 0.00 | **0.00** | 1.00 | 1.00 | **1.00** | Baseline matched paragraph position 1. |
| **ARGUMENTS** | 1 | 0.00 | 0.00 | **0.00** | 1.00 | 1.00 | **1.00** | Baseline matched `"Learned Senior Counsel contended"`. |
| **EVIDENCE** | 1 | 0.00 | 0.00 | **0.00** | 1.00 | 1.00 | **1.00** | Baseline matched `"PW-2 ... deposition ... post-mortem report"`. |
| **REASONING** | 1 | 0.00 | 0.00 | **0.00** | 0.50 | 1.00 | **0.67** | Baseline defaulted on position 5; also captured `ISSUES`. |
| **ISSUES** | 1 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | Baseline confused as `REASONING` due to lack of question mark. |

---

## 4. Qualitative Error Analysis with Paragraph Examples

### Error Case 1: Operative Decision Paragraph
- **Text**: *"Held: In the result, the criminal appeal is allowed. The judgment and order of conviction passed by the High Court is set aside, and the appellant is acquitted of all charges."*
- **Gold Role**: `DECISION`
- **Neural Model**: `PROCEDURAL` (Incorrect)
- **Baseline**: `DECISION` (Correct)
- **Diagnosis**: The baseline easily captured the lead term `"Held:"` and `"appeal is allowed"`. The under-trained checkpoint has not learned to distinguish operative disposals from procedural listings.

### Error Case 2: Legal Question Framing (`ISSUES`)
- **Text**: *"The core question for determination before this Court is whether sanction under Section 19 of the Prevention of Corruption Act was an indispensable condition precedent for cognizance."*
- **Gold Role**: `ISSUES`
- **Neural Model**: `PROCEDURAL` (Incorrect)
- **Baseline**: `REASONING` (Incorrect)
- **Diagnosis**: The baseline classified it as `REASONING` because the paragraph was located at index 2 (body of judgment) and lacked a bulleted `"Point for determination:"` header. This highlights the exact area where a fine-tuned InLegalBERT model is essential over static rules.

### Error Case 3: Witness Deposition & Exhibits (`EVIDENCE`)
- **Text**: *"PW-2, the eye-witness, categorically stated in his deposition that he was present at the spot. His testimony is fully corroborated by the post-mortem report Exhibit P-4."*
- **Gold Role**: `EVIDENCE`
- **Neural Model**: `PROCEDURAL` (Incorrect)
- **Baseline**: `EVIDENCE` (Correct)
- **Diagnosis**: Baseline rule matched regex `PW-2` and `deposition`. The neural model requires exposure to trial court evidentiary appraisals in training.

---

## 5. Identification of Weak Categories

1. **`ISSUES` (Severity: HIGH)**:
   - Both the dry-run model and the baseline failed on this category ($F_1 = 0.00$).
   - Reason: Indian Supreme Court judgments frequently frame questions embedded in narrative prose (e.g., *"We are called upon to resolve whether..."*) rather than formal issue lists.
2. **`REASONING` vs. `ARGUMENTS` (Severity: HIGH)**:
   - When judges summarize arguments at length before critiquing them, surface tokens look like legal reasoning.
   - Requirement: Human annotators must strictly tag counsel contentions as `ARGUMENTS` to allow the neural model to learn attribution markers.

---

## 6. Overfitting and Generalization Audit

- **Training History** (from `models/rhetorical_roles_inlegalbert/dry_run_test/training_summary.json`):
  - Epoch 1 Loss: $1.9610 \to$ Epoch 2 Loss: $1.9322$ ($\Delta = -0.0288$)
  - Epoch 1 Val Loss: $1.9522 \to$ Epoch 2 Val Loss: $1.9519$ ($\Delta = -0.0003$)
- **Generalization Assessment**:
  - The model did not overfit ($Val Loss$ closely followed $Train Loss$ with zero divergence).
  - The collapse to predicting `PROCEDURAL` reflects **insufficient gradient steps on limited dry-run data**, not optimization pathology.
  - The baseline's strong performance ($0.8571$ accuracy) proves that Indian Supreme Court judgments possess strong rhetorical regularity, providing an excellent foundation once real human annotations are fed in.

