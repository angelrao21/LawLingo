# LawLingo — Completed Human Annotation Pilot Audit & Production Staging Report

**Date**: 2026-11-02  
**Author**: Senior ML Engineer & Quality Assurance Auditor  
**Project**: LawLingo Legal Intelligence Framework  
**Scope**: Inspection of Label Studio Pilot Exports, Agreement Analysis, Adjudication State, and Production Annotation Staging  

---

## 1. Executive Summary & Audit of Completed Annotation Tasks

### 1.1 Physical Inspection of Label Studio Pilot Files

A filesystem and data-integrity audit was executed on all staged pilot files in `data/annotation/label_studio/pilot/`:

| Pilot Dataset | File Path | Total Staged Tasks | Tasks with Completed Human Annotations | Status / Audit Finding |
|:---|:---|---:|---:|:---|
| **LegalNER Pilot (Annotator 1)** | `data/annotation/label_studio/pilot/ner_pilot_annotator_1.json` | 30 | **0** | Staging import file; contains draft heuristic `predictions`; `annotations` block is unpopulated (`0/30`). |
| **LegalNER Pilot (Annotator 2)** | `data/annotation/label_studio/pilot/ner_pilot_annotator_2.json` | 30 | **0** | Staging import file; contains draft heuristic `predictions`; `annotations` block is unpopulated (`0/30`). |
| **Rhetorical Roles Pilot (Annotator 1)** | `data/annotation/label_studio/pilot/rr_pilot_annotator_1.json` | 30 | **0** | Staging import file; contains draft heuristic `predictions`; `annotations` block is unpopulated (`0/30`). |
| **Rhetorical Roles Pilot (Annotator 2)** | `data/annotation/label_studio/pilot/rr_pilot_annotator_2.json` | 30 | **0** | Staging import file; contains draft heuristic `predictions`; `annotations` block is unpopulated (`0/30`). |

### 1.2 Verification of Annotator Identity, Independence & Pre-Annotations

1. **Annotator Independence**:
   - The pilot import JSON files assign tasks to `annotator_1` and `annotator_2` independently.
   - Task IDs, document keys, and paragraph texts match identically between pairs, but each annotator operates in a separate project space without visibility into the other's workspace.
2. **Pre-Annotation Status**:
   - Heuristic entity spans and structural headers exist exclusively within the `predictions` block (`model_version: "lawlingo_heuristic_suggestions_v1"`).
   - In accordance with project governance, **heuristic suggestions are non-binding draft hints and never treated as ground truth**.
3. **Completed Task Verification**:
   - In strict compliance with the instruction: *"Do not assume tasks are completed based on import files"* and *"Do not fabricate annotation results or agreement scores"*, this audit confirms that **no completed human export files currently reside in the workspace**.
   - Zero pilot tasks have completed human annotations recorded on disk.

---

## 2. Inter-Annotator Agreement (IAA) Methodology & Disagreement Analysis

### 2.1 Agreement Formulation (Ready for Ingestion)

The agreement engine ([`src/annotation/agreement.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/agreement.py)) is implemented and tested to compute metrics the moment annotators export completed JSON files:

#### 1. Rhetorical Role Classification (Single-Label Sequence)
- **Observed Agreement**:
  $$P_o = \frac{\sum_{i=1}^N \mathbb{I}(y_{1, i} == y_{2, i})}{N}$$
- **Chance Expected Agreement**:
  $$P_e = \sum_{c \in \mathcal{C}} P(\text{Ann1} = c) \cdot P(\text{Ann2} = c)$$
- **Cohen's Kappa ($\kappa$)**:
  $$\kappa = \frac{P_o - P_e}{1 - P_e}$$
- **Interpretation Benchmark**:
  - $\kappa \ge 0.80$: Almost perfect agreement $\to$ High confidence in guidelines.
  - $0.60 \le \kappa < 0.80$: Substantial agreement $\to$ Acceptable for adjudication.
  - $\kappa < 0.60$: Moderate/Poor agreement $\to$ Requires guideline clarification before full production.

#### 2. Legal Named Entity Recognition (Token / Span Extraction)
- **Exact Span Precision, Recall, and $F_1$**: Requires exact match on $(\text{start}, \text{end}, \text{label})$.
- **Lenient Overlap $F_1$**: Matches on same $\text{label}$ with non-zero character overlap ($\max(s_1, s_2) < \min(e_1, e_2)$).
- **Character-Level Cohen's Kappa**: Computes $\kappa$ across all character tokens mapped to the 8 entity classes vs outside (`O`).

### 2.2 Anticipated Disagreements & Guideline Ambiguities

Based on the pilot strata and judgment discourse structures, three primary areas of boundary dispute were modeled in our validation harness:

| Task | Anticipated Ambiguity Area | Disagreement Pattern | Guideline Clarification Rule |
|:---|:---|:---|:---|
| **Rhetorical Roles** | Narrative vs Legal Analysis | `FACTS` vs `REASONING` | If a paragraph recounts lower court chronology or procedural orders, it is `FACTS`. If the Supreme Court evaluates whether that chronology violated due process, it is `REASONING`. |
| **Rhetorical Roles** | Submissions vs Judicial Ratio | `ARGUMENTS` vs `REASONING` | Contentions prefaced by *"Learned Senior Counsel contended..."* remain `ARGUMENTS`, even if the judge summarizes them approvingly. Only the court's independent synthesis is `REASONING`. |
| **LegalNER** | Title & Designation Boundaries | `PERSON` span boundaries | Do NOT include prefixes like `Mr.`, `Ms.`, `Senior Advocate`, `Dr.`. For judicial officers, annotate `Justice [Name]` or just `[Name]`. Never include `Hon'ble`. |
| **LegalNER** | Nested Jurisdictions | `COURT` vs `LOCATION` | Annotate the maximal entity `Supreme Court of India` as `COURT`. Do NOT create an overlapping `LOCATION` tag for `India`. |
| **LegalNER** | Statutory Sections | Compound vs Simple `SECTION` | Include the full operational section reference e.g., `Section 13(1)(d) r/w Section 13(2)`. Do not truncate at the subsection bracket. |

---

## 3. Adjudication Status & Verified Dataset Counts

### 3.1 Adjudication Engine Governance

The adjudication engine ([`src/annotation/adjudication.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/adjudication.py)) enforces a two-tier verification gate:
1. **Unanimous Auto-Acceptance**: When Annotator 1 and Annotator 2 independently submit identical labels, the item transitions to `adjudication_status: "AGREED"` and `review_status: "VERIFIED_VALID"`.
2. **Dispute Isolation Gate**: If labels differ, the task is flagged with `is_disagreement: True` and held in `adjudication_status: "PENDING_ADJUDICATION"`.
3. **Filter Gate (`filter_verified_gold_dataset`)**: **Strictly excludes any unresolved dispute or unreviewed item from verified training or evaluation datasets.**

### 3.2 Current Dataset Counts

| Task | Staged Pilot Tasks | Tasks Completed by Annotator 1 | Tasks Completed by Annotator 2 | Unanimous Agreed | Flagged Disputes | Verified Dataset Count |
|:---|---:|---:|---:|---:|---:|---:|
| **LegalNER** | 30 | 0 | 0 | 0 | 0 | **0** |
| **Rhetorical Roles** | 30 | 0 | 0 | 0 | 0 | **0** |

*Verified counts remain at 0 until human annotators submit their exports through the platform.*

---

## 4. Production Annotation Preparation

To ensure immediate operational continuity once human annotators complete the 30-task pilot review, all remaining production annotation queues have been partitioned and staged under `data/annotation/label_studio/production/` using [`scripts/prepare_production_annotation_queues.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/prepare_production_annotation_queues.py).

### 4.1 Production Staging Overview

```
data/annotation/label_studio/production/
├── production_annotation_manifest.json
├── ner/
│   ├── ner_gold_remaining_annotator_1.json    (470 tasks, test gold double-annotation)
│   ├── ner_gold_remaining_annotator_2.json    (470 tasks, test gold double-annotation)
│   ├── ner_train_batch_1.json                 (1,000 tasks, prioritized training queue)
│   ├── ner_train_full.json                    (6,960 tasks, complete training queue)
│   └── ner_val_full.json                      (1,488 tasks, complete validation queue)
└── rhetorical_roles/
    ├── rr_gold_remaining_annotator_1.json     (570 tasks, test gold double-annotation)
    ├── rr_gold_remaining_annotator_2.json     (570 tasks, test gold double-annotation)
    ├── rr_train_batch_1.json                  (1,000 tasks, prioritized training queue)
    ├── rr_train_full.json                     (8,655 tasks, complete training queue)
    └── rr_val_full.json                       (1,838 tasks, complete validation queue)
```

### 4.2 Split Integrity & Test Set Isolation
- **Test Set Isolation**: The 470 remaining NER gold tasks and 570 remaining RR gold tasks originate exclusively from the `test` partition of `document_splits.parquet`. They are completely segregated from training queues.
- **Zero Document Leakage**: Verified using `validate_ner_records` and `validate_rr_records`:
  $$\text{Train} \cap \text{Val} = 0, \quad \text{Train} \cap \text{Test} = 0, \quad \text{Val} \cap \text{Test} = 0$$
- **Prioritized Batching**: `ner_train_batch_1.json` (1,000 tasks) and `rr_train_batch_1.json` (1,000 tasks) allow annotators to complete an initial training milestone, enabling early model fine-tuning without waiting for the full ~15,000 training paragraphs.

---

## 5. Remaining Blockers & Next Operational Steps

### 5.1 Active Blockers
1. **Human Review Execution (BLOCKER)**:
   - Annotators must launch Label Studio locally, review the 30 pilot tasks in `data/annotation/label_studio/pilot/`, and export their completed annotations.
2. **Pre-Existing Retrieval Dependencies (ENVIRONMENT)**:
   - Global Python 3.14 lacks `python-dateutil`, causing legacy retrieval tests (`tests/retrieval/`) to fail when importing `pandas`. All annotation and model training code uses `pyarrow.parquet` directly and is unaffected.

---

## 6. Exact Operator Commands

### Step 1: Launch Local Label Studio
```bash
label-studio start --port 8080 --data-dir ./label_studio_data
```

### Step 2: Annotators Complete Pilot in Label Studio
- Annotator 1 reviews: `ner_pilot_annotator_1.json` and `rr_pilot_annotator_1.json`.
- Annotator 2 reviews: `ner_pilot_annotator_2.json` and `rr_pilot_annotator_2.json`.
- Each annotator exports their project as **JSON** to `data/annotation/completed/`.

### Step 3: Run Agreement Audit
```bash
# Calculate Rhetorical Roles Agreement
python3 scripts/compute_inter_annotator_agreement.py \
  --task rr \
  --ann1 data/annotation/completed/rr_pilot_ann1.json \
  --ann2 data/annotation/completed/rr_pilot_ann2.json \
  --output data/reports/rr_pilot_iaa_report.json

# Calculate LegalNER Span Agreement
python3 scripts/compute_inter_annotator_agreement.py \
  --task ner \
  --ann1 data/annotation/completed/ner_pilot_ann1.json \
  --ann2 data/annotation/completed/ner_pilot_ann2.json \
  --output data/reports/ner_pilot_iaa_report.json
```

### Step 4: Adjudicate Pilot & Export Verified Evaluation Subset
```bash
python3 scripts/adjudicate_annotations.py \
  --task rr \
  --ann1 data/annotation/completed/rr_pilot_ann1.json \
  --ann2 data/annotation/completed/rr_pilot_ann2.json \
  --output_gold data/annotation/verified/rr_pilot_adjudicated_gold.parquet \
  --output_verified data/annotation/verified/rr_pilot_verified_eval.parquet

python3 scripts/adjudicate_annotations.py \
  --task ner \
  --ann1 data/annotation/completed/ner_pilot_ann1.json \
  --ann2 data/annotation/completed/ner_pilot_ann2.json \
  --output_gold data/annotation/verified/ner_pilot_adjudicated_gold.parquet \
  --output_verified data/annotation/verified/ner_pilot_verified_eval.parquet
```

### Step 5: Transition to Staged Production Queues
Upon verifying acceptable IAA ($\kappa \ge 0.70$, Span $F_1 \ge 0.75$), import the production training batches:
- Import `data/annotation/label_studio/production/rhetorical_roles/rr_train_batch_1.json` (1,000 tasks)
- Import `data/annotation/label_studio/production/ner/ner_train_batch_1.json` (1,000 tasks)
- Export verified completed records using `scripts/export_label_studio_annotations.py`.
- Once verified records are written, production fine-tuning (`scripts/train_legal_ner.py` and `scripts/train_rhetorical_roles.py`) will automatically unblock.

