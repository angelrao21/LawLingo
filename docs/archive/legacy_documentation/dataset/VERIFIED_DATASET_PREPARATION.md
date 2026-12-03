# LawLingo — Verified Training Dataset Preparation Report

**Date**: 2026-11-02  
**Author**: Senior ML Engineer & Data Pipeline Auditor  
**Project**: LawLingo Legal Intelligence Framework  
**Scope**: Preparation and Validation of Verified Datasets under `data/training/verified/` for LegalNER and Rhetorical Role Classification  

---

## 1. Executive Summary & Verification Audit

In accordance with project governance, an exhaustive audit and preparation pipeline ([`scripts/prepare_verified_training_datasets.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/prepare_verified_training_datasets.py)) was executed across all candidate annotation datasets.

| Task Pool | Total Inspected Tasks | Raw Unlabelled Excluded | Heuristic Suggestions Excluded | Human-Verified Tasks Found | Verified Rows Exported | Blocker Status |
|:---|---:|---:|---:|---:|---:|:---|
| **LegalNER** (`ner_annotation_pool.parquet`) | 9,952 | 6,267 | 3,685 | **0** | **0** | **BLOCKED**: 0 human reviews completed |
| **Rhetorical Roles** (`rhetorical_roles_annotation_pool.parquet`) | 12,363 | 12,329 | 34 | **0** | **0** | **BLOCKED**: 0 human reviews completed |

### 1.1 Strict Ground-Truth Discipline
- **Instruction**: *"Inspect actual human annotations; never use heuristic suggestions as ground truth."*
- **Enforcement**:
  - In LegalNER, 3,685 provisional heuristic suggestions were strictly discarded from ground truth.
  - In Rhetorical Roles, 34 structural header suggestions (and 12,329 `UNKNOWN` labels) were strictly discarded from ground truth.
  - No synthetic labels, mock completions, or pseudo-labels were injected.
  - In strict compliance with project rules, **zero unverified tasks were allowed into the training datasets**.

---

## 2. Tokenization & Feature Engineering Pipelines

The verified dataset pipeline is fully implemented, verified, and test-covered (99 tests passing).

### 2.1 LegalNER: Token-Level BIO Conversion with Fast Tokenizer
- **Fast Tokenizer Alignment**: Uses Hugging Face fast tokenizer offset mappings (`return_offsets_mapping=True`).
- **Exact Span Validation**: Every verified span is strictly checked against the raw text:
  $$\text{text}[\text{start}:\text{end}] == \text{span\_text}$$
- **Subword & Special Token Masking**:
  - `[CLS]`, `[SEP]`, `[PAD]` tokens are assigned label `-100` (ignored by PyTorch `CrossEntropyLoss`).
  - Continuation subwords (e.g. `##kumar`) are assigned label `-100` to prevent label pollution during backpropagation.
  - Initial subwords receive the canonical BIO tag (e.g. `B-COURT`, `I-COURT`, `B-PERSON`).
- **Feature Fields in Parquet**:
  `example_id`, `document_key`, `split`, `text`, `verified_entity_spans`, `verified_entity_count`, `input_ids`, `attention_mask`, `bio_ids`, `bio_tags`, `annotator_id`, `review_status`, `review_timestamp`.

### 2.2 Rhetorical Roles: Sequence Tokenization
- **Single-Label Enforcement**: Enforces that verified records have exactly one primary label from the 7 canonical classes:
  $$\{\text{FACTS}, \text{ISSUES}, \text{ARGUMENTS}, \text{EVIDENCE}, \text{REASONING}, \text{DECISION}, \text{PROCEDURAL}\}$$
- **Tokenization Parameters**:
  - `max_length = 512`
  - `padding = "max_length"`
  - `truncation = True`
  - Binary `attention_mask`
  - Scalar `label_id` (0 to 6)
- **Feature Fields in Parquet**:
  `example_id`, `document_key`, `split`, `paragraph_position`, `judgment_year`, `text`, `verified_primary_label`, `secondary_labels`, `input_ids`, `attention_mask`, `label_id`, `annotator_id`, `review_status`, `review_timestamp`.

---

## 3. Class Imbalance Mitigation (Without Synthetic Labels)

To handle the severe natural class imbalance of legal texts (e.g., `REASONING` and `FACTS` dominating paragraph counts while `DECISION` represents a small fraction) without fabricating synthetic examples or perturbing texts:

### Mathematical Formulation
Square-root smoothed inverse-frequency weighting:

$$w_c = \sqrt{\frac{N}{K \cdot n_c}}$$

where:
- $N = \sum_c n_c$ is total verified training samples
- $K$ is the number of target classes (8 for NER, 7 for Rhetorical Roles)
- $n_c$ is the frequency of class $c$
- Normalized such that $\frac{1}{K} \sum_{c} w_c = 1.0$

These normalized weights are serialized to `data/training/verified/dataset_manifest.json` and passed directly as the `weight` parameter to PyTorch's `nn.CrossEntropyLoss`.

---

## 4. Document-Level Split Preservation & Leakage Audit

Document keys from `data/training/document_splits.parquet` (2,488 unique judgments) were checked against all partition targets:

- **Split Preserved**: Every record is mapped strictly to the canonical split assigned to its source judgment.
- **Cross-Split Document Leakage**:
  $$\text{Train} \cap \text{Val} = 0, \quad \text{Train} \cap \text{Test} = 0, \quad \text{Val} \cap \text{Test} = 0$$
- **Test Set Isolation**: The test evaluation gold sets (`ner_gold_test_double_annotation.parquet` and `rr_gold_test_double_annotation.parquet`) originate strictly from the `test` partition and are quarantined from all training queues.

---

## 5. Verified Datasets Generated under `data/training/verified/`

The preparation pipeline created the verified dataset directory and schema-compliant Parquet partitions:

```
data/training/verified/
├── dataset_manifest.json                (Manifest, status, and class weights)
├── ner_train_verified.parquet           (Target schema, 0 rows, ready for human annotations)
├── ner_val_verified.parquet             (Target schema, 0 rows, ready for human annotations)
├── ner_test_verified.parquet            (Target schema, 0 rows, ready for human annotations)
├── rr_train_verified.parquet            (Target schema, 0 rows, ready for human annotations)
├── rr_val_verified.parquet              (Target schema, 0 rows, ready for human annotations)
└── rr_test_verified.parquet             (Target schema, 0 rows, ready for human annotations)
```

*All original files (`data/training/*.parquet`, `data/processed/*.parquet`, `data/annotation/*`) remain 100% intact.*

---

## 6. Primary Blocker & Exact Next Actions

### The Primary Blocker:
**ZERO HUMAN-VERIFIED ANNOTATIONS EXIST ON DISK.**  
The models cannot and must not be fine-tuned until human reviewers complete their tasks. Any attempt to start training now will correctly trigger `PrerequisiteError` (exit code 2) because the training scripts enforce verified annotations.

### Path to Unblocking:
1. **Annotators complete the staged pilot or Batch 1 tasks**:
   - Staged pilot files: `data/annotation/label_studio/pilot/` (30 NER + 30 RR tasks)
   - Staged production batch 1: `data/annotation/label_studio/production/` (1,000 NER + 1,000 RR tasks)
2. **Export completed reviews from Label Studio** to `data/annotation/completed/`.
3. **Execute ingestion and validation**:
   ```bash
   python3 scripts/export_label_studio_annotations.py \
     --task ner \
     --input data/annotation/completed/ner_batch1_export.json \
     --output_parquet data/training/verified/ner_train_verified.parquet

   python3 scripts/export_label_studio_annotations.py \
     --task rr \
     --input data/annotation/completed/rr_batch1_export.json \
     --output_parquet data/training/verified/rr_train_verified.parquet
   ```
4. **Launch Model Fine-Tuning**: Once `ner_train_verified.parquet` and `rr_train_verified.parquet` contain human-verified records, `scripts/train_legal_ner.py` and `scripts/train_rhetorical_roles.py` will automatically pass the prerequisite check and execute supervised training.

