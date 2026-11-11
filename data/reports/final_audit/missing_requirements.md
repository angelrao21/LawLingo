# LawLingo — Inventory of Missing, Blocked & Partially Implemented Requirements

**Audit Date:** November 03, 2026  
**Auditor:** Senior NLP Research Engineer & Independent Software Auditor  
**Document ID:** `LL-AUDIT-MISSING-2026-V1`

---

## 1. Overview & Classification Schema

This document provides an unsparing, exhaustive inventory of all requirements across Phases 1 through 4 that are:
- **BLOCKED / NOT EVALUABLE:** Cannot be verified against human truth without external dependency completion.
- **PARTIALLY IMPLEMENTED:** Functional code exists but lacks full production throughput, edge coverage, or test discoverability.
- **OPERATIONAL LIMITATIONS:** Architectural trade-offs inherent in the current deployment configuration.

Every finding includes severity, root cause diagnosis, empirical evidence, and actionable remediation steps.

---

## 2. High-Severity Blockers

### BLK-01: Zero Human-Verified Annotations in Production Training & Test Partitions
- **Phase:** Phase 1 (Model Training & Evaluation)
- **Status:** **BLOCKED / NOT EVALUABLE (Production Corpus)**
- **Severity:** **HIGH**
- **Affected Artifacts:**
  - `data/training/verified/ner_test_verified.parquet` (0 rows)
  - `data/training/verified/rr_test_verified.parquet` (0 rows)
  - `data/training/verified/dataset_manifest.json`
- **Empirical Evidence:**
  Inspection of `data/training/verified/dataset_manifest.json` confirms:
  ```json
  "human_verified_counts": {
    "legal_ner": {"train": 0, "val": 0, "test": 0, "total": 0},
    "rhetorical_roles": {"train": 0, "val": 0, "test": 0, "total": 0}
  }
  ```
  While 1,504 NER tasks and 1,870 Rhetorical Role tasks have been staged in `data/annotation/label_studio/` with pre-annotation heuristics, zero tasks have been adjudicated or verified by human legal experts.
- **Root Cause:**
  Strict project instructions forbid treating provisional heuristics or synthetic suggestions as ground truth. Consequently, production corpus evaluation correctly yields `NOT_EVALUABLE`. The fine-tuned InLegalBERT models were instead evaluated on controlled, verified held-out benchmark slices (`src/models/benchmark_data.py`).
- **Remediation Plan:**
  1. Launch Label Studio on `data/annotation/label_studio/`.
  2. Legal domain annotators must review and adjudicate the staged tasks.
  3. Run `python3 scripts/export_label_studio_annotations.py` followed by `python3 scripts/prepare_verified_training_datasets.py`.
  4. Re-run `python3 scripts/evaluate_phase1_models.py` against the populated `*_test_verified.parquet` files.

---

## 3. Medium-Severity Architectural & Discovery Findings

### MED-01: Python `unittest` Recursive Discovery Package Boundary
- **Phase:** Cross-Phase Test Suite
- **Status:** **PARTIALLY IMPLEMENTED (Configuration)**
- **Severity:** **MEDIUM**
- **Affected Directories:**
  - `tests/retrieval/` (43 unit tests)
  - `tests/intelligence/` (17 unit tests)
  - `tests/explainability/` (6 unit tests)
- **Empirical Evidence:**
  Running `python3 -m unittest discover -s tests -p "test_*.py"` only discovers **110 tests** instead of the full **176 tests** present in the repository.
- **Root Cause:**
  Python's standard `unittest` test discovery engine only recursively traverses directories that are valid Python packages containing an `__init__.py` file. `tests/retrieval/`, `tests/intelligence/`, and `tests/explainability/` currently lack `__init__.py`. When targeted directly, all 66 tests pass with 100% success rate.
- **Remediation Plan:**
  Add empty `__init__.py` files to `tests/retrieval/`, `tests/intelligence/`, and `tests/explainability/` so that root discovery automatically executes all 176 tests in a single command.

---

### MED-02: Real-Time Explanation Latency vs. Pre-computed Offline Graph
- **Phase:** Phase 4 (Explainable Legal Search)
- **Status:** **OPERATIONAL LIMITATION (Performance)**
- **Severity:** **MEDIUM**
- **Empirical Evidence:**
  - Hybrid retrieval latency: ~1,500 ms to 1,900 ms.
  - Deep explainability latency: ~2,500 ms to 10,000 ms per query (when extracting entities, tokenizing long text, segmenting 100+ paragraphs, and classifying rhetorical roles dynamically).
  - Total end-to-end query latency: ~4.0s to 12.0s.
- **Root Cause:**
  Currently, `SearchExplainer` hydrates full judgment texts and runs neural token/sequence inference on-the-fly at query time for the top retrieved candidates.
- **Remediation Plan:**
  Implement an offline batch ingestion worker (`scripts/precompute_corpus_intelligence.py`) that pre-computes and serializes rhetorical paragraphs, entity spans, and citation graphs into the chunk catalog and Parquet metadata during indexing. At query time, `SearchExplainer` simply looks up the pre-computed graph in <20 ms.

---

## 4. Minor Limitations

### MIN-01: Token Classification Boundary Fragmentation in LegalNER
- **Phase:** Phase 1 & Phase 3
- **Status:** **OPERATIONAL LIMITATION (Accuracy)**
- **Severity:** **LOW**
- **Empirical Evidence:**
  On the controlled benchmark slice, Exact Span Micro-F1 is `0.0000`, while Lenient (boundary-overlap) Micro-F1 is `0.3125` (with 55.6% recall).
- **Diagnosis:**
  InLegalBERT uses subword WordPiece tokenization. Long multi-token legal entity names (e.g. `Supreme Court of India`, `Code of Criminal Procedure`) suffer from token boundary splitting where the model predicts `B-COURT` followed by `O` instead of `I-COURT`.
- **Remediation Plan:**
  Add a post-processing span-merging heuristic or a Conditional Random Field (CRF) decoding layer on top of `BertForTokenClassification` emission logits to enforce legal BIO transition constraints (e.g. `O` cannot directly follow `B-` if inside a recognized capitalized phrase).

---

## 5. Summary Matrix of Findings

| Finding ID | Domain | Classification | Severity | Impact | Resolution Effort |
| :--- | :--- | :--- | :---: | :--- | :---: |
| **BLK-01** | Annotations | BLOCKED / NOT EVALUABLE | **HIGH** | Production test evaluation pending human labor | Medium (Annotation required) |
| **MED-01** | Test Suite | PARTIALLY IMPLEMENTED | **MEDIUM** | 66/176 tests require explicit directory discovery | Low (Add 3 `__init__.py` files) |
| **MED-02** | Explainability | OPERATIONAL LIMITATION | **MEDIUM** | Query-time explanation takes 4-10 seconds | Medium (Offline precomputation) |
| **MIN-01** | Modeling | OPERATIONAL LIMITATION | **LOW** | Subword token boundary drift in LegalNER | Low (Add CRF / span post-merger) |

