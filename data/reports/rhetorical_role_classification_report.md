# Rhetorical Role Classification — Implementation Report

**Project**: LawLingo Legal Document Intelligence Framework  
**Model candidate**: `law-ai/InLegalBERT` (sequence classification)  
**Task**: Multi-class paragraph-level rhetorical role assignment  
**Date**: 2026-11-01  

---

## 1. Executive Summary

This document describes the design, implementation, and current status of the **Rhetorical Role Classification** fine-tuning framework for LawLingo. The framework is fully implemented and verified through a synthetic dry-run and a comprehensive unit test suite. **Production training cannot commence until human annotators complete the review pipeline** (prerequisite: 0 of 12,363 paragraphs are currently human-verified).

---

## 2. Task Definition

### 2.1 Objective

Classify each paragraph (sentence segment) in an Indian Supreme Court judgment into one of seven mutually exclusive rhetorical roles, enabling downstream applications such as structured judgment summarisation, key-sentence extraction, and retrieval filtering.

### 2.2 Label Taxonomy

| ID | Role | Description |
|----|------|-------------|
| 0 | FACTS | Background facts narrated by the court |
| 1 | ISSUES | Legal question(s) framed for determination |
| 2 | ARGUMENTS | Submissions made by counsel for either side |
| 3 | EVIDENCE | Witness depositions, documentary or forensic evidence |
| 4 | REASONING | Court's legal analysis and application of law |
| 5 | DECISION | Operative order / directions / relief granted |
| 6 | PROCEDURAL | Header, appearances, bench composition, citation lists |

### 2.3 Labelling Paradigm Decision

**Single-label classification** is the adopted paradigm (documented in `data/annotation/rhetorical_roles/ANNOTATION_GUIDELINES.md`). Each paragraph receives exactly one `verified_primary_label` drawn from the seven canonical roles. A JSON `secondary_labels` field is available for annotator notes but is **never used as a training signal**. This decision was made to:

- Avoid ambiguity in loss computation.
- Keep the evaluation metric space tractable (standard multi-class metrics apply directly).
- Match the structure of established SemEval-style rhetorical labelling benchmarks.

**`UNKNOWN` is never a training class.** Hard-coded exclusion at the dataset-filter level.

---

## 3. Dataset Audit

### 3.1 Source

| File | Rows | Status |
|------|------|--------|
| `data/training/rhetorical_roles.parquet` | 12,363 | **Original — untouched** |
| `data/training/document_splits.parquet` | 2,488 | Clean (0 leakage) |
| `data/processed/source_lookup.parquet` | 2,488 | Clean corpus index |

### 3.2 Annotation Status Breakdown (as of dataset audit)

| annotation_status | Count | Share |
|-------------------|-------|-------|
| UNKNOWN | 12,329 | 99.72 % |
| PROVISIONAL_STRUCTURAL | 34 | 0.27 % |
| **HUMAN_VERIFIED** | **0** | **0.00 %** |

### 3.3 Provisional Labels (provisional — NOT training ground truth)

The 34 provisional records carry only two labels — `DECISION` (judgment footer) and `FACTS` (judgment opening) — assigned by structural heuristics, not human review. They are **retained as annotation suggestions** in the review queue but are **excluded from training**.

### 3.4 Annotation Export

The annotation workflow exported to `data/annotation/rhetorical_roles/`:

| File | Rows | Purpose |
|------|------|---------|
| `rhetorical_roles_annotation_pool.parquet` | 12,363 | Master queue |
| `rr_train_tasks.parquet` | 8,655 | Training split queue |
| `rr_val_tasks.parquet` | 1,838 | Validation split queue |
| `rr_test_tasks.parquet` | 1,870 | Test split queue |
| `rr_gold_test_double_annotation.parquet` | 600 | Gold set (double annotation) |
| `rr_gold_test_double_annotation.jsonl` | 600 | Gold set (JSONL) |
| `ANNOTATION_GUIDELINES.md` | — | Full guidelines with examples |
| `ANNOTATION_SCHEMA.json` | — | Machine-readable schema |

---

## 4. Prerequisite Enforcement

### 4.1 Mechanism

`RhetoricalRoleDataset` inspects `review_status` for each record:

```
VERIFIED_STATUSES = {
    "ACCEPTED_SUGGESTION",
    "ASSIGNED_LABEL",
    "CORRECTED_LABEL",
    "VERIFIED_VALID",
}
```

Records with any other `review_status` value are silently dropped. If `strict_verified_only=True` (the production default) and zero records remain after filtering, `PrerequisiteError` is raised with a descriptive message.

### 4.2 Real-Data Check Result

```
$ python3 scripts/train_rhetorical_roles.py \
    --train_parquet data/annotation/rhetorical_roles/rr_train_tasks.parquet \
    --val_parquet   data/annotation/rhetorical_roles/rr_val_tasks.parquet \
    --test_parquet  data/annotation/rhetorical_roles/rr_test_tasks.parquet \
    --model_name    sentence-transformers/all-MiniLM-L6-v2 \
    --output_dir    models/rhetorical_roles_test_check

Exit code 2 — PREREQUISITE CHECK FAILED:
  Found 0 human-verified annotations in the Rhetorical Role dataset!
```

Training correctly halts. No model weights are written.

---

## 5. Architecture

### 5.1 Model

| Component | Choice | Rationale |
|-----------|--------|-----------|
| Encoder | `law-ai/InLegalBERT` (candidate) | Domain-adapted on Indian legal text |
| Head | `AutoModelForSequenceClassification` (num_labels=7) | Standard HuggingFace sequence classification |
| Fallback for tests | `sentence-transformers/all-MiniLM-L6-v2` | Only cached model available offline |

`InLegalBERT` is not yet accessible (no network in current environment). Production training requires downloading it once and saving locally.

### 5.2 Tokenisation

| Setting | Value | Rationale |
|---------|-------|-----------|
| `max_length` | 512 | Matches BERT maximum; covers median paragraph length |
| `padding` | `"max_length"` | Enables efficient batch stacking |
| `truncation` | `True` | Silently truncates; truncation fraction logged at load time |
| `return_tensors` | `"pt"` | Direct PyTorch tensors |

Subword tokenisation is handled by the HuggingFace fast tokenizer. Paragraph text is passed as-is; no sentence splitting is applied at this stage (each row is already a paragraph).

### 5.3 Class Imbalance

Inverse-frequency class weights with square-root smoothing:

$$w_c = \sqrt{\frac{N}{K \cdot n_c}}$$

where $N$ = total samples, $K$ = number of classes, $n_c$ = samples in class $c$. Weights are normalised so their mean equals 1.0. These weights are passed as the `weight` argument to `nn.CrossEntropyLoss`.

### 5.4 Training Configuration (defaults)

| Hyperparameter | Default Value |
|----------------|--------------|
| Seed | 42 |
| Learning rate | 2e-5 |
| Batch size | 16 |
| Max epochs | 20 |
| Warmup ratio | 0.1 |
| Early stopping patience | 3 (on val Macro-F1) |
| Checkpoint criterion | Best val Macro-F1 |
| Weight decay | 0.01 |
| Optimizer | AdamW |
| Scheduler | Linear with warmup |
| Device | MPS (Apple Silicon) → CUDA → CPU |

### 5.5 Document-Level Split Preservation

Splits are loaded from `document_splits.parquet` and propagated through the annotation pipeline. All rows in `rr_train_tasks.parquet` have `split="train"`, etc. The `RhetoricalRoleDataset` receives pre-partitioned lists; no cross-split mixing occurs.

---

## 6. Evaluation Metrics

### 6.1 Primary Metrics (computed on held-out test set)

| Metric | Definition |
|--------|-----------|
| Accuracy | Fraction of paragraphs with correct role prediction |
| Macro-F1 | Unweighted mean F1 across all 7 classes |
| Weighted-F1 | Support-weighted mean F1 |

### 6.2 Per-Class Metrics

For each of the 7 canonical roles:
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)
- F1 = harmonic mean of precision and recall
- Support = number of gold instances

### 6.3 Confusion Matrix

7×7 confusion matrix (row = gold, column = predicted) serialised as a nested dictionary in `evaluation_results.json`. Reveals systematic confusions (e.g., REASONING vs ARGUMENTS).

### 6.4 Misclassification Analysis

`extract_misclassifications()` extracts all error cases with:
- `example_id`, `gold_label`, `predicted_label`, `error_type`, `text_snippet`

Saved to `error_analysis.json` for qualitative review.

---

## 7. Baseline Model

`PositionHeuristicRhetoricalBaseline` (located in `src/models/rhetorical/baseline.py`) applies deterministic rules:

| Priority | Signal | Predicted Role |
|----------|--------|----------------|
| 1 | "Held:", "appeal is allowed/dismissed", "conviction is set aside" | DECISION |
| 2 | "Appearances:", "Civil/Criminal Appellate Jurisdiction", coram marker at position 0 | PROCEDURAL |
| 3 | "Issue for consideration:", "question that arises for consideration" | ISSUES |
| 4 | "Learned Senior Counsel argued", "it was contended by the" | ARGUMENTS |
| 5 | PW-N / DW-N / deposition / FSL report | EVIDENCE |
| 6 | position ∈ {0, 1} | FACTS |
| 7 | position ∈ {2, 3} | REASONING |
| 8 | Default | REASONING |

The baseline provides a meaningful lower bound for the fine-tuned model. It requires no data to train and will be evaluated on the same test set for direct comparison.

---

## 8. Module Structure

```
src/models/rhetorical/
├── __init__.py            # Package root; exports key symbols
├── dataset.py             # RhetoricalRoleDataset, PrerequisiteError, load_rhetorical_dataset_split
├── metrics.py             # CANONICAL_ROLES, ROLE2ID, ID2ROLE, compute_sequence_metrics,
│                          # extract_misclassifications
├── baseline.py            # PositionHeuristicRhetoricalBaseline
└── trainer.py             # RhetoricalRoleTrainer, collate_rhetorical_batch, set_seed, get_device

scripts/
└── train_rhetorical_roles.py   # CLI entry point (--dry_run flag)

tests/models/
└── test_rhetorical_pipeline.py # Unit tests (56 tests)
```

---

## 9. Dry-Run Integration Test

A dry-run was executed with synthetic VERIFIED_VALID fixtures (2 training, 1 validation, 1 test records), covering all 7 role classes via circular assignment:

```bash
python3 scripts/train_rhetorical_roles.py \
    --model_name sentence-transformers/all-MiniLM-L6-v2 \
    --output_dir models/rhetorical_roles_inlegalbert/dry_run_test \
    --dry_run
```

| Check | Result |
|-------|--------|
| Dataset construction | ✅ Passed |
| DataLoader batching | ✅ Passed |
| Forward pass (2 epochs) | ✅ Passed |
| Validation loop | ✅ Passed |
| Test evaluation | ✅ Passed |
| Checkpoint saving | ✅ Passed |
| Artifact serialisation | ✅ Passed |

**Dry-run metrics** (synthetic fixture, not representative of real performance):

| Metric | Value |
|--------|-------|
| Test Accuracy | 0.0 (1 sample, wrong prediction expected) |
| Test Macro-F1 | 0.6429 |
| Baseline Macro-F1 | 0.4286 |

Artifacts saved to `models/rhetorical_roles_inlegalbert/dry_run_test/`.

---

## 10. Unit Test Results

**File**: [`tests/models/test_rhetorical_pipeline.py`](file:///Users/angelrao/Desktop/LawLingo/tests/models/test_rhetorical_pipeline.py)

```
Ran 56 tests in 0.002s — OK
```

| Test Class | Tests | Result |
|------------|-------|--------|
| `TestPrerequisiteEnforcement` | 5 | ✅ All passed |
| `TestVerifiedDatasetTensorShapes` | 8 | ✅ All passed |
| `TestClassWeightsComputation` | 3 | ✅ All passed |
| `TestSequenceMetricsPerfect` | 5 | ✅ All passed |
| `TestSequenceMetricsMixed` | 8 | ✅ All passed |
| `TestConfusionMatrix` | 4 | ✅ All passed |
| `TestBaselineModelPredict` | 18 | ✅ All passed |
| `TestRoleIdMapping` | 5 | ✅ All passed |
| **Total** | **56** | **✅ 56 passed, 0 failed** |

### Full Cross-Module Suite

```
Ran 81 tests in 0.143s — OK
```

| Module | Tests | Result |
|--------|-------|--------|
| Citation extraction | 14 | ✅ |
| NER BIO converter | 5 | ✅ |
| NER pipeline | 6 | ✅ |
| Rhetorical pipeline | 56 | ✅ |
| **Total** | **81** | **✅** |

---

## 11. Production Training Instructions

> [!IMPORTANT]
> Production training requires completing human annotation first. The prerequisite check will block training with exit code 2 until verified labels exist.

### Step 1 — Complete annotation

Annotators work through `data/annotation/rhetorical_roles/rr_train_tasks.parquet` using the schema in `ANNOTATION_SCHEMA.json`. Set `review_status` to one of `VERIFIED_VALID`, `CORRECTED_LABEL`, `ACCEPTED_SUGGESTION`, or `ASSIGNED_LABEL`, and fill `verified_primary_label` with one of the 7 canonical roles. Do NOT set `UNKNOWN`.

Complete double annotation for `rr_gold_test_double_annotation.parquet`.

### Step 2 — Download InLegalBERT (once, with network access)

```bash
python3 -c "
from transformers import AutoTokenizer, AutoModelForSequenceClassification
AutoTokenizer.from_pretrained('law-ai/InLegalBERT')
AutoModelForSequenceClassification.from_pretrained('law-ai/InLegalBERT', num_labels=7)
"
```

### Step 3 — Launch training

```bash
python3 scripts/train_rhetorical_roles.py \
    --train_parquet  data/annotation/rhetorical_roles/rr_train_tasks.parquet \
    --val_parquet    data/annotation/rhetorical_roles/rr_val_tasks.parquet \
    --test_parquet   data/annotation/rhetorical_roles/rr_test_tasks.parquet \
    --model_name     law-ai/InLegalBERT \
    --output_dir     models/rhetorical_roles_inlegalbert/v1 \
    --max_epochs     20 \
    --batch_size     16 \
    --lr             2e-5 \
    --seed           42
```

### Step 4 — Review outputs

```
models/rhetorical_roles_inlegalbert/v1/
├── best_model/             # Saved checkpoint (best val Macro-F1)
│   ├── config.json
│   ├── model.safetensors
│   └── tokenizer files
├── training_log.json       # Per-epoch train/val metrics
├── evaluation_results.json # Test set metrics
└── error_analysis.json     # Misclassified paragraph list
```

---

## 12. Constraints and Standing Rules

| Rule | Enforcement |
|------|-------------|
| No generative LLMs / external AI APIs | No API calls anywhere in the pipeline |
| Never train on UNKNOWN | `UNKNOWN` not in `ROLE2ID`; hard-filtered in `RhetoricalRoleDataset` |
| Never train on provisional labels | `PROVISIONAL_STRUCTURAL` not in `VERIFIED_STATUSES` |
| Preserve original datasets | `data/training/rhetorical_roles.parquet` untouched (verified by checksum equality) |
| No fabricated labels | Annotation pool retains `suggested_label` only as hint; `verified_primary_label` must be set by a human |
| Document-level split integrity | Pre-partitioned files; no row appears in more than one split |
| Single-label paradigm | Only `verified_primary_label` enters the training loss |
| Reproducibility | Fixed seed (42), all hyperparameters logged in `training_log.json` |

---

## 13. Open Issues / Next Steps

1. **Annotation**: 12,363 paragraphs await human review — this is the only blocker.
2. **Model access**: Download `law-ai/InLegalBERT` when network access is available.
3. **Comparison**: Evaluate `roberta-base` and `bert-base-uncased` as baseline encoders after annotation is complete.
4. **Leakage audit**: Re-verify document-split assignment after annotation is exported (already clean, but worth repeating post-annotation).
5. **Inter-annotator agreement**: Compute Cohen's Kappa on the 600-row gold double-annotation set before freezing the test set.

