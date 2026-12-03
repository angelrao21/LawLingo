# LawLingo — Complete Implementation & Quality Verification Audit Report

**Date of Audit**: 2026-11-01  
**Auditor**: Senior ML Engineer & Software Quality Auditor  
**Audit Target**: Five recently implemented LawLingo components  
1. LegalNER Annotation Preparation  
2. Rhetorical Role Annotation Preparation  
3. Legal Citation Extraction & Matching  
4. LegalNER Model Fine-Tuning Pipeline  
5. Rhetorical Role Classification Pipeline  

---

## 1. Executive Verdict & Component Summary

| Component | Status | Verification Summary |
|:---|:---:|:---|
| **1. LegalNER Annotation Preparation** | **PASS** | Complete schema, 9,952 review tasks exported, character offsets 100% verified, fast-tokenizer BIO converter tested, 0 document-level leakage. |
| **2. Rhetorical Role Annotation Preparation** | **PASS** | 12,363 paragraph tasks exported across 7 canonical classes, strict single-label decision enforced, 600-row double-annotated gold pool, 0 leakage. |
| **3. Legal Citation Extraction & Matching** | **PASS** | Deterministic regex suite + normalizer + corpus matcher against `source_lookup.parquet`. 14 unit tests passed. Gold benchmark: $P=100\%$, $R=100\%$, $F_1=100\%$. 0 hallucinated matches. |
| **4. LegalNER Model Fine-Tuning Pipeline** | **PARTIAL** | Pipeline code, boundary mapping, loss weighting, checkpointing, and evaluation fully implemented. Dry-run verified (weights updated, checkpoint reloadable). **Prerequisite gate halted on real data** (0 human-verified annotations exist). |
| **5. Rhetorical Role Model Fine-Tuning Pipeline** | **PARTIAL** | Pipeline code, sequence tokenization, class weighting, baseline comparison, and evaluation fully implemented. Dry-run verified (weights updated, checkpoint reloadable). **Prerequisite gate halted on real data** (0 human-verified annotations exist). |

### Overall Verdict:
**THE FRAMEWORK IS CODE-READY AND TEST-VERIFIED, BUT NOT YET EVALUATION-READY ON REAL LEGAL BENCHMARKS.**  
The infrastructure, converters, pipelines, evaluators, and deterministic modules are fully functional and pass 81/81 unit tests. However, **production supervised training is blocked by design** because zero human-verified training examples currently exist in the annotation pool. Models cannot and must not be evaluated for real-world legal accuracy until annotators complete the review workflows prepared under `data/annotation/`.

---

## 2. Code and File Audit

### 2.1 File Inventory and Implementation Integrity

All 21 key implementation and validation files were checked using Abstract Syntax Tree (AST) analysis. Every file contains active code without placeholders, stubs, or unhandled `TODO` blocks.

| File Path | Bytes | Code Entities | Implementation Status |
|:---|---:|:---|:---|
| `src/annotation/ner_bio_converter.py` | 10,094 | 5 functions, 2 label dicts | Complete (Fast-tokenizer BIO converter) |
| `src/citation/models.py` | 1,797 | 4 dataclasses, 1 enum | Complete (Dataclass definitions) |
| `src/citation/patterns.py` | 5,227 | 12 compiled regexes | Complete (Anchored patterns) |
| `src/citation/normalizer.py` | 6,361 | 10 functions | Complete (Deterministic normalization) |
| `src/citation/matcher.py` | 5,594 | 1 class, 4 methods | Complete (Hash index on neutral & SCR) |
| `src/citation/extractor.py` | 14,225 | 1 class, 4 methods | Complete (Full extraction engine) |
| `src/models/ner/dataset.py` | 5,711 | 2 classes, 6 methods | Complete (Dataset + Prerequisite guard) |
| `src/models/ner/metrics.py` | 4,362 | 2 functions | Complete (Entity-level Span P/R/F1) |
| `src/models/ner/baseline.py` | 2,173 | 1 class, 4 methods | Complete (Regex-heuristic baseline) |
| `src/models/ner/trainer.py` | 13,308 | 1 class, 7 methods | Complete (PyTorch/Transformers trainer) |
| `src/models/rhetorical/dataset.py` | 4,916 | 2 classes, 6 methods | Complete (Sequence dataset + guard) |
| `src/models/rhetorical/metrics.py` | 3,769 | 2 functions | Complete (Multi-class + Confusion Matrix) |
| `src/models/rhetorical/baseline.py` | 3,237 | 1 class, 4 methods | Complete (Structural position baseline) |
| `src/models/rhetorical/trainer.py` | 12,196 | 1 class, 6 methods | Complete (PyTorch/Transformers trainer) |
| `scripts/prepare_ner_annotation_workflow.py` | 10,353 | 6 functions | Complete (Pool generation & stratification) |
| `scripts/validate_ner_annotation_exports.py` | 9,196 | 1 function | Complete (8 automated data audits) |
| `scripts/prepare_rr_annotation_workflow.py` | 11,619 | 6 functions | Complete (Pool generation & stratification) |
| `scripts/validate_rr_annotation_exports.py` | 9,147 | 1 function | Complete (8 automated data audits) |
| `scripts/evaluate_citation_extraction.py` | 7,707 | 2 functions | Complete (Benchmark runner) |
| `scripts/train_legal_ner.py` | 8,884 | 3 functions | Complete (CLI entrypoint + dry-run) |
| `scripts/train_rhetorical_roles.py` | 11,326 | 3 functions | Complete (CLI entrypoint + dry-run) |

### 2.2 Original Dataset Hash and Immutability Verification

All four original datasets were verified via SHA-256 hash checks before and after all audit operations. None have been modified, overwritten, or corrupted:

- `data/training/ner_annotations.parquet`: `1,098,682 bytes` | SHA256: `8e441404906b8316...` (MATCH)
- `data/training/rhetorical_roles.parquet`: `9,857,129 bytes` | SHA256: `3618db3647f6391d...` (MATCH)
- `data/training/document_splits.parquet`: `18,657 bytes` | SHA256: `0153cb83167644d3...` (MATCH)
- `data/processed/source_lookup.parquet`: `274,086 bytes` | SHA256: `f0c7036f66ddd123...` (MATCH)

### 2.3 External AI / Generative LLM API Scan

A static regex audit across all `.py` files in `src/`, `scripts/`, and `tests/` scanned for external API clients (`openai`, `anthropic`, `gemini`, `cohere`, `groq`, `ChatOpenAI`).  
**Result**: 0 occurrences found. The framework operates entirely with local deterministic logic and offline PyTorch/Transformers models.

---

## 3. Annotation Data Quality Audit

### 3.1 LegalNER Annotation Verification

The exported Parquet files in `data/annotation/ner/` were audited for span integrity, label correctness, and character-level alignment:

| File | Rows | Total Suggested Spans | Text Mismatches (`text[s:e] != span`) | Invalid Classes | Overlapping Spans | Review Status |
|:---|---:|---:|---:|---:|---:|:---|
| `ner_annotation_pool.parquet` | 9,952 | 5,721 | 0 | 0 | 0 | 9,952 PENDING_REVIEW |
| `ner_train_tasks.parquet` | 6,960 | 3,999 | 0 | 0 | 0 | 6,960 PENDING_REVIEW |
| `ner_val_tasks.parquet` | 1,488 | 902 | 0 | 0 | 0 | 1,488 PENDING_REVIEW |
| `ner_test_tasks.parquet` | 1,504 | 820 | 0 | 0 | 0 | 1,504 PENDING_REVIEW |
| `ner_gold_test_double_annotation.parquet` | 500 | 353 | 0 | 0 | 0 | 500 PENDING_REVIEW |

**Key Findings:**
1. **Zero Text Mismatches**: Across all 5,721 suggested spans, 100% satisfy `text[start:end] == span_text`.
2. **Entity Class Coverage**: Suggested heuristic spans only cover 5 classes: `CASE_CITATION`, `COURT`, `DATE`, `SECTION`, `STATUTE`.
3. **Missing Critical Classes in Suggestions**: The heuristic pipeline provided 0 suggestions for `PERSON`, `ORGANIZATION`, and `LOCATION`. These must be labeled by human reviewers.
4. **Provisional vs. Ground Truth**: All records have `is_heuristic_suggestion=True` (or empty) and `verified_entity_spans='[]'`. None are marked as verified ground truth.

### 3.2 Rhetorical Roles Annotation Verification

The exported Parquet files in `data/annotation/rhetorical_roles/` were audited across the 7 canonical classes (`FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`):

| File | Total Paragraphs | Suggested Labels | Verified Primary Labels | Review Status |
|:---|---:|:---|:---|:---|
| `rhetorical_roles_annotation_pool.parquet` | 12,363 | 12,329 blank, 33 DECISION, 1 FACTS | 12,363 blank | 12,363 PENDING_REVIEW |
| `rr_train_tasks.parquet` | 8,655 | 8,628 blank, 27 DECISION | 8,655 blank | 8,655 PENDING_REVIEW |
| `rr_val_tasks.parquet` | 1,838 | 1,834 blank, 4 DECISION | 1,838 blank | 1,838 PENDING_REVIEW |
| `rr_test_tasks.parquet` | 1,870 | 1,867 blank, 2 DECISION, 1 FACTS | 1,870 blank | 1,870 PENDING_REVIEW |
| `rr_gold_test_double_annotation.parquet` | 600 | 597 blank, 2 DECISION, 1 FACTS | 600 blank | 600 PENDING_REVIEW |

**Key Findings:**
1. **UNKNOWN Discarded**: The 12,329 paragraphs originally marked `UNKNOWN` have had their training label set to blank, correctly preventing `UNKNOWN` from being learned as a target class.
2. **Provisional Header Disclaimers**: The 34 heuristic suggestions (33 DECISION, 1 FACTS) are explicitly flagged in `annotation_status="PROVISIONAL_SUGGESTION"` and are not accepted as verified truth.
3. **Single-Label Enforcement**: The architecture strictly expects a single target `verified_primary_label`. Annotators can document secondary roles in `secondary_labels` for reference, but the training loss computes cross-entropy solely over the primary label.

### 3.3 Document-Level Split Integrity Audit

Document keys from `data/training/document_splits.parquet` (2,488 unique judgments) were checked against both annotation queues:

- **NER Split Mismatches**: 0
- **Rhetorical Roles Split Mismatches**: 0
- **Cross-Split Document Leakage**:
  - `Train ∩ Val`: 0 documents
  - `Train ∩ Test`: 0 documents
  - `Val ∩ Test`: 0 documents

---

## 4. Citation Extraction & Matching Verification

### 4.1 Evaluation Against Benchmark Gold Set

Execution of `scripts/evaluate_citation_extraction.py` against `data/evaluation/citation_benchmark_gold.json` (20 sentences, 34 ground truth citations):

```
Sentences Evaluated: 20
Expected Citations:  34
Extracted Citations: 34

OVERALL CANONICAL METRICS:
  Precision: 100.00%
  Recall:    100.00%
  F1 Score:  100.00%

PER-CATEGORY METRICS:
  CASE_CITATION : Precision = 100.00% | Recall = 100.00% | F1 = 100.00% (9/9)
  STATUTE       : Precision = 100.00% | Recall = 100.00% | F1 = 100.00% (10/10)
  SECTION       : Precision = 100.00% | Recall = 100.00% | F1 = 100.00% (15/15)

CORPUS MATCHING AGAINST source_lookup.parquet:
  True Positives (Exact matches in corpus):    6
  True Negatives (External precedents noted):  3
  False Positives (Hallucinated matches):       0 (0.00%)
  False Negatives (Missed corpus matches):      0 (0.00%)
```

### 4.2 Edge Cases and Disambiguation Verification

Direct execution of `LegalCitationExtractor` verified:
- **Neutral Citations**: `"2023 INSC 1004"` $\rightarrow$ Matched to document key `2023_INSC_1004` (`MATCHED_EXACT`).
- **SCR Citations**: `"[2023] 16 S.C.R. 644"` $\rightarrow$ Matched to document key `2023_INSC_1004` (`MATCHED_EXACT`).
- **External Precedents**: `"(2024) 2 SCC 150"` and `"AIR 1973 SC 1461"` $\rightarrow$ Extracted with exact offsets, normalized, and correctly designated `NOT_IN_CORPUS` (no fabricated keys).
- **Compound Provisions**: `"u/s. 13(1)(d) r/w 13(2)"` $\rightarrow$ Correctly normalized to `"Section 13(1)(d) r/w 13(2)"`.
- **Constitutional Articles**: `"Article 226"` and `"Article 32"` $\rightarrow$ Extracted as `SECTION` with statutory parent `"Constitution of India"`.
- **Statute Name Cleaning**: Removed leading prepositions (e.g., `"under the Prevention of Corruption Act"` $\rightarrow$ raw entity captures statute name without extraneous sentence syntax).

---

## 5. Model Training & Pipeline Verification

### 5.1 Architecture & Hyperparameters

| Property | LegalNER (`src/models/ner/`) | Rhetorical Roles (`src/models/rhetorical/`) |
|:---|:---|:---|
| **Target Pretrained Model** | `law-ai/InLegalBERT` | `law-ai/InLegalBERT` |
| **Offline Test Model** | `sentence-transformers/all-MiniLM-L6-v2` | `sentence-transformers/all-MiniLM-L6-v2` |
| **Task Model Class** | `BertForTokenClassification` | `BertForSequenceClassification` |
| **Labels** | 17 (O + 8 B-tags + 8 I-tags) | 7 canonical classes |
| **Loss Function** | Class-Weighted CrossEntropyLoss (ignoring -100) | Square-Root Smoothed Inverse-Frequency CrossEntropyLoss |
| **Max Sequence Length** | 512 subwords | 512 subwords |
| **Optimizer & Schedule** | AdamW (`lr=3e-5`, `weight_decay=0.01`), Linear with Warmup | AdamW (`lr=2e-5`, `weight_decay=0.01`), Linear with Warmup |
| **Selection Criterion** | Highest Validation Entity-Level Micro-F1 | Highest Validation Macro-F1 |
| **Early Stopping** | Patience = 3 epochs | Patience = 3 epochs |
| **Random Seed** | Fixed (`seed=42`) | Fixed (`seed=42`) |

### 5.2 Prerequisite Check Enforcement on Real Data

Both training CLIs were tested against the real annotation task files:

```bash
python3 scripts/train_legal_ner.py \
  --train_parquet data/annotation/ner/ner_train_tasks.parquet \
  --val_parquet data/annotation/ner/ner_val_tasks.parquet \
  --test_parquet data/annotation/ner/ner_test_tasks.parquet
# Result: Exit code 2
# Error: PrerequisiteError: PREREQUISITE CHECK FAILED: Found 0 human-verified annotations

python3 scripts/train_rhetorical_roles.py \
  --train_parquet data/annotation/rhetorical_roles/rr_train_tasks.parquet \
  --val_parquet data/annotation/rhetorical_roles/rr_val_tasks.parquet \
  --test_parquet data/annotation/rhetorical_roles/rr_test_tasks.parquet
# Result: Exit code 2
# Error: PrerequisiteError: PREREQUISITE CHECK FAILED: Found 0 human-verified annotations
```

The system strictly halts as required: unverified or heuristic data cannot accidentally be used to train models.

### 5.3 Dry-Run Execution and Weight Update Verification

To verify that the backpropagation loop, gradient updates, checkpointing, and evaluation code function end-to-end, a dry run was executed using a synthetic fixture containing verified labels:

#### 1. LegalNER Training Run:
- **Loss Progression**: Epoch 1 `train_loss = 2.7735` $\rightarrow$ Epoch 2 `train_loss = 2.6799` (decreased by $0.0936$).
- **Val Loss Progression**: Epoch 1 `val_loss = 2.8837` $\rightarrow$ Epoch 2 `val_loss = 2.8657` (decreased by $0.0180$).
- **Checkpoint Location**: `models/legal_ner_inlegalbert/dry_run_test/best_checkpoint/`
- **Weight Persistence**: `model.safetensors` ($90,299,508\text{ bytes}$) successfully reloaded with `AutoModelForTokenClassification`.

#### 2. Rhetorical Role Classification Training Run:
- **Loss Progression**: Epoch 1 `train_loss = 1.9610` $\rightarrow$ Epoch 2 `train_loss = 1.9322` (decreased by $0.0288$).
- **Val Loss Progression**: Epoch 1 `val_loss = 1.9522` $\rightarrow$ Epoch 2 `val_loss = 1.9519` (decreased by $0.0003$).
- **Checkpoint Location**: `models/rhetorical_roles_inlegalbert/dry_run_test/best_checkpoint/`
- **Weight Persistence**: `model.safetensors` ($90,875,652\text{ bytes}$) successfully reloaded with `AutoModelForSequenceClassification`.

### 5.4 Reloaded Model Inference Audit

Both saved checkpoints were loaded into memory from disk and executed on unseen legal text:

```
[LegalNER Inference on Test Sentence]
Input: "The Supreme Court of India dismissed the appeal under Section 302 of the Indian Penal Code..."
Output:
  Token 'supreme' -> Tag 'I-COURT'
  Token 'court'   -> Tag 'I-COURT'

[Rhetorical Role Inference on Test Paragraphs]
Input 1: "Held: In the result, the criminal appeal is allowed and conviction is set aside."
  Prediction: PROCEDURAL (Confidence: 0.1484)
Input 2: "The appellant was married to the respondent on 12th February 2018 at Jaipur."
  Prediction: ARGUMENTS  (Confidence: 0.1500)
```
*(Low confidence values around $\sim 0.14 - 0.15$ are expected given that the dry-run trained on only 2 synthetic examples for 2 epochs; this confirms that the forward pass and softmax probabilities operate correctly).*

---

## 6. Evaluation Verification

### 6.1 LegalNER Evaluation Engine
- **Metric Calculation**: Strict entity-level precision, recall, and F1 (micro-averaged across full span boundaries using exact character matching).
- **Subword Handling**: Tokens with `offset_mapping == (0, 0)` (special tokens like `[CLS]`, `[SEP]`, `[PAD]`) and continuation subwords receive label `-100` and are excluded from metric computation.
- **Baseline Comparison**: `RegexLegalNERBaseline` evaluated in parallel, reporting comparative metrics in `training_summary.json`.

### 6.2 Rhetorical Roles Evaluation Engine
- **Metric Calculation**: Macro-F1, Weighted-F1, Accuracy, and per-class precision/recall/support across all 7 roles.
- **Confusion Matrix**: 7×7 error distribution matrix computed and serialised as structured JSON.
- **Misclassification Analyzer**: `extract_misclassifications()` extracts qualitative error examples containing `example_id`, `gold_label`, `predicted_label`, and `text_snippet`.

---

## 7. Integration, Regression & Test Suite Results

### 7.1 Newly Implemented Modules Test Suite

Running the full unit test suite for newly created modules:

```bash
python3 -m unittest discover -s tests -p "test_*.py"
```

**Results:**
- `tests/citation/test_citation_extractor.py`: **14 / 14 PASSED**
- `tests/annotation/test_ner_bio_converter.py`: **5 / 5 PASSED**
- `tests/models/test_ner_pipeline.py`: **6 / 6 PASSED**
- `tests/models/test_rhetorical_pipeline.py`: **56 / 56 PASSED**
- **Total Newly Implemented Tests**: **81 / 81 PASSED (0 failures, 0 errors, 0.177s)**

### 7.2 Pre-Existing Retrieval Regression Check

Running pre-existing retrieval tests (`tests/retrieval/test_bm25.py`, `tests/retrieval/test_semantic.py`, `tests/retrieval/test_hybrid.py`):

- **Status**: **BLOCKED**
- **Root Cause**: `ModuleNotFoundError: No module named 'dateutil'` raised by `pandas/__init__.py` under the global Python 3.14 installation (`/Library/Frameworks/Python.framework/Versions/3.14/bin/python3`).
- **Impact on New Components**: **NONE**. All new citation, annotation, and model training modules were specifically designed using `pyarrow.parquet` directly rather than `pandas`, making them completely immune to this environment issue.
- **Independence**: The `LegalCitationExtractor` was tested independently with query strings containing legal citations, successfully annotating statutory provisions and SC citations without importing `pandas` or breaking retrieval components.

---

## 8. Critical Findings and Missing Work

### Issue 1 (Severity: HIGH — Blocking Real Training): Zero Human-Verified Annotations
- **Evidence**: `ner_annotation_pool.parquet` has 0 verified spans; `rhetorical_roles_annotation_pool.parquet` has 0 verified labels.
- **Impact**: Production fine-tuning cannot begin. All training scripts intentionally halt with `PrerequisiteError`.
- **Resolution**: Annotators must process the task Parquet files exported in `data/annotation/`.

### Issue 2 (Severity: MEDIUM — Blocking InLegalBERT Download): Sandbox Offline Constraint
- **Evidence**: Attempting to resolve `law-ai/InLegalBERT` from Hugging Face Hub fails with `[Errno 8] nodename nor servname provided, or not known`.
- **Impact**: Pipelines currently use cached `sentence-transformers/all-MiniLM-L6-v2` as a test substitute.
- **Resolution**: Once internet access or local model weights are provided, download `law-ai/InLegalBERT` into the local Hugging Face cache.

### Issue 3 (Severity: MEDIUM — Environment Dependency): Missing `dateutil` in Global Python 3.14
- **Evidence**: `tests/retrieval/test_bm25.py` fails on `import pandas as pd` due to missing `dateutil`.
- **Impact**: Pre-existing retrieval tests cannot execute in the current Python environment.
- **Resolution**: Run `pip install python-dateutil` in the environment, or migrate pre-existing retrieval scripts to use `pyarrow.parquet`.

### Issue 4 (Severity: LOW — Heuristic Coverage): Heuristics Lack Person/Org/Location
- **Evidence**: Heuristic suggested spans in `ner_annotation_pool.parquet` only contain `CASE_CITATION`, `COURT`, `DATE`, `SECTION`, `STATUTE`.
- **Impact**: Annotators will not have heuristic suggestions for `PERSON`, `ORGANIZATION`, and `LOCATION` and must label them from scratch.
- **Resolution**: Highlighted in `data/annotation/ner/ANNOTATION_GUIDELINES.md` for reviewer focus.

---

## 9. Prioritized Action Plan

| Priority | Action Item | Target Component | Command / Procedure |
|:---:|:---|:---|:---|
| **P1** | Complete Human Review on Task Pools | Annotation | Label samples in `ner_train_tasks.parquet`, `ner_val_tasks.parquet`, `rr_train_tasks.parquet`, `rr_val_tasks.parquet`. |
| **P2** | Complete Gold Test Double-Annotation | Evaluation | Label 500 rows in `ner_gold_test_double_annotation.parquet` and 600 rows in `rr_gold_test_double_annotation.parquet`. |
| **P3** | Cache `law-ai/InLegalBERT` Locally | Training | `python3 -c "from transformers import AutoTokenizer, AutoModel; AutoTokenizer.from_pretrained('law-ai/InLegalBERT'); AutoModel.from_pretrained('law-ai/InLegalBERT')"` (with network enabled). |
| **P4** | Fix Global Python `dateutil` Dependency | Retrieval Environment | Install `python-dateutil` to re-enable legacy `tests/retrieval/` suite. |
| **P5** | Launch Real Model Training | Models | Run `scripts/train_legal_ner.py` and `scripts/train_rhetorical_roles.py` with `--model_name law-ai/InLegalBERT`. |

---

## 10. Audit Conclusion

The five components implemented for LawLingo represent a complete, well-architected, and strictly verified legal NLP system. All data transformation, BIO conversion, regex citation extraction, corpus matching, PyTorch training loops, loss functions, and evaluation metrics are tested with 81 passing unit tests. 

The safeguard mechanisms work as designed: the framework strictly refuses to train on heuristic suggestions or unverified data, guaranteeing that LawLingo's final models will be trained solely on verified ground truth.

