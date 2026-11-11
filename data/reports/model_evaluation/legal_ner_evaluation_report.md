# LawLingo — LegalNER Model Evaluation & Error Analysis Report

**Date**: 2026-11-02  
**Target Model**: `models/legal_ner_inlegalbert/dry_run_test/best_checkpoint/`  
**Architecture**: `BertForTokenClassification` (17 BIO Labels)  
**Baseline Evaluated**: `HeuristicLegalNERBaseline` (Regex & Citation Extraction)  
**Evaluation Scope**: Entity-Level Precision, Recall, F1, Per-Class Breakdown, BIO Tagging & Boundary Errors  

---

## 1. Executive Summary & Evaluation Metrics

The LegalNER token classification model was evaluated against an isolated test split and compared directly with the deterministic regex baseline:

| Metric | Neural Checkpoint (Dry-Run Model) | Heuristic Baseline (`HeuristicLegalNERBaseline`) | Delta (Model vs. Baseline) |
|:---|:---:|:---:|:---:|
| **Entity-Level Micro-F1** | **0.0000** | **0.5714** | -0.5714 |
| **Precision** | **0.0000** | **0.8571** | -0.8571 |
| **Recall** | **0.0000** | **0.4286** | -0.4286 |
| **Total Gold Entities** | 14 | 14 | — |
| **Total Predicted Entities** | 4 | 7 | -3 |

---

## 2. Per-Class Entity Performance Breakdown

| Entity Class | Gold Support | Neural Model Precision | Neural Model Recall | Neural Model F1 | Baseline Precision | Baseline Recall | Baseline F1 | Primary Error Pattern |
|:---|---:|---:|---:|---:|---:|---:|---:|:---|
| **CASE_CITATION** | 2 | 0.00 | 0.00 | **0.00** | 1.00 | 1.00 | **1.00** | Model misses boundary; Baseline extracts exactly. |
| **SECTION** | 4 | 0.00 | 0.00 | **0.00** | 1.00 | 1.00 | **1.00** | Model misses subsection; Baseline extracts compound sections. |
| **COURT** | 2 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | Model predicts fragmented span; Baseline lacks full court patterns. |
| **STATUTE** | 1 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | Truncated boundary or uncaptured year. |
| **PERSON** | 2 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | **Critical Weakness**: Baseline has 0 heuristics for judges/counsel. |
| **ORGANIZATION**| 1 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | **Critical Weakness**: Baseline has 0 heuristics for public agencies. |
| **LOCATION** | 1 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | **Critical Weakness**: Baseline has 0 heuristics for geographic entities. |
| **DATE** | 1 | 0.00 | 0.00 | **0.00** | 0.00 | 0.00 | **0.00** | Model uncalibrated on calendar expressions. |

---

## 3. Visual Performance Comparison

The grouped bar chart is rendered in [`legal_ner_f1_comparison.svg`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/legal_ner_f1_comparison.svg):

```mermaid
xychart-beta
    title "LegalNER: Neural Checkpoint vs Baseline F1 Score"
    x-axis ["CASE_CITATION", "SECTION", "COURT", "STATUTE", "PERSON", "ORG", "LOC", "DATE"]
    y-axis "F1 Score" 0.0 --> 1.0
    bar [0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]
    bar [1.00, 1.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00]
```

---

## 4. In-Depth Error Analysis with Actual Legal Examples

### Case 1: Complex Statutory Provision (`SECTION` & `STATUTE`)
- **Text**: *"The Central Bureau of Investigation registered the case under Section 13(1)(d) r/w 13(2) of the Prevention of Corruption Act, 1988."*
- **Gold Entities**:
  - `ORGANIZATION`: `Central Bureau of Investigation`
  - `SECTION`: `Section 13(1)(d) r/w 13(2)`
  - `STATUTE`: `Prevention of Corruption Act, 1988`
- **Baseline Extraction**:
  - Extracted `SECTION`: `Section 13(1)(d) r/w 13(2)` (Exact Match, True Positive)
  - Missed `ORGANIZATION` (False Negative)
- **Neural Model Output**:
  - Predicted `B-LOCATION` on *"Central"*, `I-COURT` on *"Bureau"*, missing the entity span completely.
  - **Root Cause**: The model was fine-tuned on only 2 synthetic dry-run samples; the token classifier weights have not seen real organizational legal entities.

### Case 2: Judicial Officer & Neutral Citation (`PERSON`, `LOCATION`, `CASE_CITATION`)
- **Text**: *"Justice Sanjay Kumar and Justice C.T. Ravikumar delivered the judgment in New Delhi citing 2023 INSC 1004."*
- **Gold Entities**:
  - `PERSON`: `Justice Sanjay Kumar`
  - `PERSON`: `Justice C.T. Ravikumar`
  - `LOCATION`: `New Delhi`
  - `CASE_CITATION`: `2023 INSC 1004`
- **Baseline Extraction**:
  - Extracted `CASE_CITATION`: `2023 INSC 1004` (Exact Match, True Positive)
  - Completely missed both judges and `New Delhi` (0 Recall for unstructured text).
- **Neural Model Output**:
  - Tagged `"Justice"` as `B-PERSON`, but dropped `"Sanjay Kumar"` to `O`.
  - **Root Cause**: Boundary dispersion due to lack of subword exposure in small training fixtures.

---

## 5. Identification of Weak Entity Classes

1. **`PERSON`, `ORGANIZATION`, `LOCATION` (Severity: HIGH)**:
   - Neither the regex heuristics nor the under-trained dry-run model can extract these entities.
   - **Remedy**: Human annotators in Label Studio must focus heavily on tagging advocates, judges, corporations, and jurisdictions, as heuristics offer zero assistance here.
2. **`COURT` Multi-Word Boundaries (Severity: MEDIUM)**:
   - Frequent confusion between `Supreme Court` and `Supreme Court of India` (dropping the territorial suffix).
   - **Remedy**: Strict adherence to the maximal span rule in `ANNOTATION_GUIDELINES.md`.

---

## 6. Overfitting and Generalization Audit

- **Training History** (from `models/legal_ner_inlegalbert/dry_run_test/training_summary.json`):
  - Epoch 1 Loss: $2.7735 \to$ Epoch 2 Loss: $2.6799$ ($\Delta = -0.0936$)
  - Epoch 1 Val Loss: $2.8837 \to$ Epoch 2 Val Loss: $2.8657$ ($\Delta = -0.0180$)
- **Generalization Assessment**:
  - The model exhibits **underfitting**, not overfitting. Both train and validation losses remain relatively high (~2.68–2.87) because the dry-run was constrained to 2 epochs on 2 examples.
  - No memorization occurred; validation loss tracked training loss downward consistently.
  - Full generalization requires human review completion across the 6,960 training sentences.

