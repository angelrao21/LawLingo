# LawLingo LegalNER Model Fine-Tuning Implementation Report

**Date**: November 1, 2026  
**Target Candidate**: `law-ai/InLegalBERT` (Token Classification)  
**Baseline Model**: `HeuristicLegalNERBaseline` (Deterministic Regex Matcher)  
**Module Code**: [`src/models/ner/`](file:///Users/angelrao/Desktop/LawLingo/src/models/ner)  
**Execution Script**: [`scripts/train_legal_ner.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/train_legal_ner.py)  

---

## 1. Executive Summary & Prerequisite Audit

We have engineered and validated the complete **Hugging Face token classification fine-tuning pipeline** for `law-ai/InLegalBERT` tailored to the 8 canonical legal entity classes:
$$\text{PERSON}, \quad \text{ORGANIZATION}, \quad \text{LOCATION}, \quad \text{COURT}, \quad \text{STATUTE}, \quad \text{SECTION}, \quad \text{CASE\_CITATION}, \quad \text{DATE}$$

### Critical Prerequisite Status
* **Prerequisite Condition**: *"Use only HUMAN-VERIFIED annotations from the LegalNER annotation dataset. Never use provisional or unlabelled examples as verified training labels. Do not claim successful training unless verified data was actually used and evaluation completed."*
* **Empirical Audit Result**:
  * Total examples in [`data/annotation/ner/ner_annotation_pool.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_annotation_pool.parquet): **9,952**
  * **Human-Verified Examples**: **0 (0.00%)**
  * Pending Review / Provisional Examples: **9,952 (100.00%)** (6,267 unlabelled, 3,685 provisional heuristics).
* **Enforcement Action**: The training pipeline implements strict validation gating. Attempting to run training on the current corpus triggers `PrerequisiteError`, refusing to treat unverified regex heuristics as ground truth. This prevents model contamination from false negatives (e.g., judge names, advocate names, and sections omitted by regexes being trained as background `O` tokens).
* **Integration Verification**: The full training loop, loss backpropagation, early stopping, test evaluation, baseline comparison, and artifact serialization were validated via dry-run integration testing on a synthetic verified fixture.

---

## 2. Token Classification Pipeline Architecture

The implementation in [`src/models/ner/`](file:///Users/angelrao/Desktop/LawLingo/src/models/ner) includes:

```
src/models/ner/
├── __init__.py         # Package exports
├── dataset.py          # PyTorch LegalNERDataset, offset mapping, -100 masking & class weighting
├── metrics.py          # CoNLL-style strict entity-level Precision, Recall, F1 and per-class metrics
├── baseline.py         # HeuristicLegalNERBaseline for comparative evaluation
└── trainer.py          # LegalNERTrainer with validation checkpointing, early stopping & artifact logging
```

### 2.1 Fast Tokenizer BIO Label Alignment
Character offset spans are aligned with subwords using Hugging Face Fast Tokenizer `offset_mapping`:
1. **Special Token Masking**: Special tokens (`[CLS]`, `[SEP]`, `[PAD]`) are assigned label ID `-100`, which PyTorch `CrossEntropyLoss` ignores during backpropagation.
2. **Subword B-I-O Tagging**: The first subword token within an entity span receives `B-<LABEL>`. Subsequent subwords within the same span receive `I-<LABEL>`.
3. **Truncation & Boundaries**: Sequences are bounded to a maximum length of 512 tokens.

### 2.2 Mitigation of Class Imbalance
In legal text, background non-entity tokens (`O`) constitute over 90% of all tokens. To prevent the model from degenerating into predicting only `O`:
* `LegalNERDataset.compute_class_weights()` computes square-root smoothed inverse-frequency weights across all 17 labels (`O`, plus $B\text{-}$ and $I\text{-}$ for 8 classes):
  $$w_c = \sqrt{\frac{N_{\text{total}}}{C \cdot N_c}}$$
* Weights are passed to `nn.CrossEntropyLoss(weight=class_weights, ignore_index=-100)`.

### 2.3 Validation Checkpointing & Early Stopping
* Evaluates strict entity-level F1 on the validation set after each training epoch.
* Automatically saves model weights to `best_checkpoint/` whenever validation entity F1 improves.
* Halts training if validation F1 fails to improve for `patience=3` consecutive epochs.

---

## 3. Strict Entity-Level Evaluation & Baseline Comparison

### 3.1 CoNLL Entity Metrics
Standard token-level accuracy is misleadingly inflated by abundant `O` tokens. The module [`src/models/ner/metrics.py`](file:///Users/angelrao/Desktop/LawLingo/src/models/ner/metrics.py) implements strict entity-level evaluation:
* An entity is scored as a **True Positive** if and only if its span boundaries $[start, end)$ and entity type match the gold annotation exactly.
* Boundary mismatches or partial overlaps are penalized as false positives and false negatives.

### 3.2 Baseline Model (`HeuristicLegalNERBaseline`)
The baseline model in [`src/models/ner/baseline.py`](file:///Users/angelrao/Desktop/LawLingo/src/models/ner/baseline.py) runs deterministic citation and statutory regexes against the test sentences and projects them into BIO tags. This serves as the benchmark against which `InLegalBERT` will be compared once human verification is complete.

---

## 4. Verification Check & Dry-Run Execution Log

### 4.1 Real Dataset Prerequisite Check (Strict Gating)
```bash
python3 scripts/train_legal_ner.py
```
**Output**:
```
=================================================================
LAWLINGO LEGALNER FINE-TUNING PIPELINE
=================================================================
Candidate Model:   law-ai/InLegalBERT
Annotation Pool:   data/annotation/ner/ner_annotation_pool.parquet
Target Output Dir: models/legal_ner_inlegalbert
Hyperparameters:   lr=3e-05, bs=8, epochs=5, seed=42
-----------------------------------------------------------------

[STEP 1] Auditing Human-Verified Annotations Prerequisite...
  Total records in pool:    9952
  Human-verified records:   0 (0.00%)
  Pending review / unverified: 9952

!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
PREREQUISITE CHECK FAILED:
Found 0 human-verified annotations in the LegalNER dataset.
All 9,952 records remain in unreviewed / provisional state.
Per project requirements:
  - Never use provisional heuristics or unlabelled records as ground truth.
  - Do not claim successful training unless verified data was used.
!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
```

### 4.2 Dry-Run Integration Test (End-to-End Pipeline Verification)
```bash
python3 scripts/train_legal_ner.py --dry_run
```
**Output**:
```
[STEP 2] Running Pipeline Integration Test on Verified Fixture...
  Verified fixture loaded: train=3, val=1, test=1
Writing model shards: 100%|███████████████████████| 1/1
[STEP 3] Dry-Run Training & Evaluation Completed Successfully!
  Artifacts saved to: models/legal_ner_inlegalbert/dry_run_test
```

Artifacts generated and verified under `models/legal_ner_inlegalbert/dry_run_test/`:
* `best_checkpoint/model.safetensors`
* `best_checkpoint/config.json`
* `best_checkpoint/tokenizer.json`
* `training_summary.json` (recording hyperparameters, epoch loss logs, test evaluation, and baseline comparison)

---

## 5. Unit Test Results

The test suite in [`tests/models/test_ner_pipeline.py`](file:///Users/angelrao/Desktop/LawLingo/tests/models/test_ner_pipeline.py) verifies 6 core components:

```
test_class_weights_computation ... ok
test_entity_metrics_boundary_mismatch ... ok
test_entity_metrics_exact_match ... ok
test_heuristic_baseline_model ... ok
test_prerequisite_enforcement_unverified_records_fail ... ok
test_verified_dataset_tensor_shapes_and_masking ... ok
----------------------------------------------------------------------
Ran 6 tests in 0.028s - ALL PASSED (100% OK)
```

---

## 6. How to Launch Full Training Once Verification is Complete

Once legal annotators populate `verified_entity_spans` in [`data/annotation/ner/ner_annotation_pool.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_annotation_pool.parquet), full training of `law-ai/InLegalBERT` can be launched via:

```bash
python3 scripts/train_legal_ner.py \
    --model_name_or_path "law-ai/InLegalBERT" \
    --annotation_path "data/annotation/ner/ner_annotation_pool.parquet" \
    --output_dir "models/legal_ner_inlegalbert" \
    --learning_rate 3e-5 \
    --batch_size 8 \
    --epochs 5 \
    --seed 42
```

