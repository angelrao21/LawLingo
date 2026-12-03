# LawLingo — Comprehensive Model Evaluation & Baseline Comparison Summary

**Date**: 2026-11-02  
**Author**: Senior ML Engineer & Evaluation Lead  
**Project**: LawLingo Legal Intelligence Framework  
**Scope**: Unified Evaluation of LegalNER and Rhetorical Role Classification Checkpoints  

---

## 1. Executive Summary & Benchmark Scorecard

A unified comparative evaluation was conducted across both LawLingo tasks, benchmarking the fine-tuned neural checkpoints against their respective domain baselines on held-out test splits.

| Model / Pipeline | Target Task | Architecture | Primary Metric | Secondary Metric | Overfitting Risk | Ready for Production? |
|:---|:---|:---|:---:|:---:|:---:|:---:|
| **HeuristicLegalNERBaseline** | LegalNER | Regex / Citation Parser | Micro-F1: **0.5714** | Precision: **0.8571** | N/A (Rule-Based) | High Precision on Citations/Sections |
| **LegalNER Checkpoint** | LegalNER | `BertForTokenClassification` | Micro-F1: **0.0000** | Precision: **0.0000** | None (Underfitted Dry-Run) | **Pending Human Annotations** |
| **PositionHeuristicBaseline** | Rhetorical Roles | Structural Position & Lexicon | Macro-F1: **0.8095** | Accuracy: **0.8571** | N/A (Rule-Based) | Strong Heuristic Baseline |
| **Rhetorical Roles Checkpoint**| Rhetorical Roles | `BertForSequenceClassification`| Macro-F1: **0.0357** | Accuracy: **0.1429** | None (Underfitted Dry-Run) | **Pending Human Annotations** |

---

## 2. Key Technical Findings

### 2.1 Why the Heuristic Baselines Outperform the Dry-Run Checkpoints
- **Baseline Strengths**:
  - The deterministic citation extractor achieves **100% precision on statutory sections and formal case citations** (`2023 INSC 1004`, `Section 302`, `AIR 1973 SC 1461`).
  - The rhetorical baseline effectively leverages regular Supreme Court judgment structures (coram/appearances at position 0 $\to$ `PROCEDURAL`, FIR/prosecution at position 1 $\to$ `FACTS`, operative orders prefaced by `"Held:"` $\to$ `DECISION`).
- **Baseline Limits (Why Neural Models Are Necessary)**:
  - The NER baseline has **0% recall on `PERSON`, `ORGANIZATION`, and `LOCATION`** because names, corporations, and cities cannot be exhaustively parsed with regexes without unacceptable false positives.
  - The rhetorical baseline fails on non-standard question framing (`ISSUES` confused as `REASONING`) and embedded submissions.
- **Neural Checkpoint Behavior**:
  - The dry-run checkpoints were trained on only 2 synthetic samples for 2 epochs as an integration smoke test.
  - As expected, they have not yet acquired generalizable legal representations and fall back to majority-class priors.
  - **Neither checkpoint overfit**: Training loss and validation loss decreased in tandem without divergence.

---

## 3. Visual Artifacts Generated

All evaluation artifacts are saved under `data/reports/model_evaluation/`:

| Artifact | Type | Description |
|:---|:---:|:---|
| [`legal_ner_f1_comparison.svg`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/legal_ner_f1_comparison.svg) | SVG Plot | Per-class F1 bar chart comparing LegalNER model vs. baseline across all 8 classes. |
| [`rhetorical_roles_confusion_matrix.svg`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/rhetorical_roles_confusion_matrix.svg) | SVG Plot | 7×7 confusion matrix heatmap displaying class predictions and error distribution. |
| [`rhetorical_roles_f1_comparison.svg`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/rhetorical_roles_f1_comparison.svg) | SVG Plot | Per-class F1 bar chart comparing Rhetorical Role model vs. baseline across all 7 roles. |
| [`legal_ner_metrics.json`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/legal_ner_metrics.json) | JSON Data | Full machine-readable metrics, per-class P/R/F1, and error analysis cases for LegalNER. |
| [`rhetorical_role_metrics.json`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/rhetorical_role_metrics.json) | JSON Data | Full machine-readable metrics, confusion matrix dict, and misclassifications for Rhetorical Roles. |
| [`legal_ner_evaluation_report.md`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/legal_ner_evaluation_report.md) | Markdown | Granular evaluation report and error analysis for LegalNER. |
| [`rhetorical_role_evaluation_report.md`](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/rhetorical_role_evaluation_report.md) | Markdown | Granular evaluation report and error analysis for Rhetorical Roles. |

---

## 4. Recommendations for Full Production Fine-Tuning

1. **Prioritize Human Review on Unstructured Entities**:
   - Annotators should focus on `PERSON` (judges, advocates, litigants), `ORGANIZATION` (appellants, corporations, police authorities), and `LOCATION` (districts, high court benches), as these are where the neural model will provide the highest marginal value over the baseline.
2. **Hybrid Deployment Opportunity**:
   - In production, a hybrid architecture combining deterministic citation extraction (for 100% precision on statutory sections and neutral citations) with InLegalBERT (for open-vocabulary entities and rhetorical discourse roles) will yield the optimal legal intelligence system.
3. **Training Trigger**:
   - As soon as the first 1,000 human-verified tasks from `data/annotation/label_studio/production/` are exported, production training should be launched with `--epochs 10 --batch_size 16 --learning_rate 2e-5`.

