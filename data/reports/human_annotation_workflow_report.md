# LawLingo — Human Annotation Workflow & Quality Verification Report

**Date**: 2026-11-02  
**Author**: Senior ML Engineer & Data Auditor  
**Project**: LawLingo Legal Intelligence Framework  
**Scope**: Legal Named Entity Recognition (`LegalNER`) & Rhetorical Role Classification (`Rhetorical Roles`)  

---

## 1. Executive Summary & Audit of Existing Tasks

### 1.1 Complete Audit of Annotation Pools

A comprehensive audit was performed across all 9,952 LegalNER annotation tasks and 12,363 Rhetorical Role annotation tasks, with special investigation into the double-annotation evaluation subsets.

| Dataset / Task Pool | Total Tasks | Review Status Breakdown | Annotator IDs Present | Verified Spans / Labels | Audit Finding |
|:---|---:|:---|:---|:---|:---|
| **LegalNER Master Pool** (`ner_annotation_pool.parquet`) | 9,952 | `PENDING_REVIEW`: 9,952 (100%) | None (`""`: 9,952) | None (`"[]"`: 9,952) | 0% Human Verified (6,267 raw, 3,685 heuristic suggestions) |
| **LegalNER Gold Evaluation Pool** (`ner_gold_test_double_annotation.parquet`) | 500 | `PENDING_REVIEW`: 500 (100%) | None (`""`: 500) | `annotator_1`: None, `annotator_2`: None, `adjudicated`: None | **Merely Prepared & Stratified**; 0 Human Annotations |
| **Rhetorical Roles Master Pool** (`rhetorical_roles_annotation_pool.parquet`) | 12,363 | `PENDING_REVIEW`: 12,363 (100%) | None (`""`: 12,363) | None (`""`: 12,363) | 0% Human Verified (12,329 raw, 34 heuristic suggestions) |
| **Rhetorical Roles Gold Evaluation Pool** (`rr_gold_test_double_annotation.parquet`) | 600 | `PENDING_REVIEW`: 600 (100%) | None (`""`: 600) | `annotator_1`: None, `annotator_2`: None, `adjudicated`: None | **Merely Prepared & Stratified**; 0 Human Annotations |

### 1.2 Investigation of the 600-Row Gold Subset (Rhetorical Roles)

A deep inspection was conducted on `data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet` (and the corresponding 500-row `ner_gold_test_double_annotation.parquet`):
- **Are these 600 rows genuinely reviewed by two human annotators?**  
  **NO.** They are **merely prepared and stratified** for double annotation.
- **Verification Evidence**:
  - `annotator_1_id`: Blank (`""`) across all 600 records.
  - `annotator_2_id`: Blank (`""`) across all 600 records.
  - `annotator_1_primary_label` and `annotator_2_primary_label`: Blank (`""`) across all 600 records.
  - `adjudicator_id`: Blank (`""`) across all 600 records.
  - `adjudication_status`: All 600 rows are marked `PENDING`.
  - `iaa_cohen_kappa`: Set to initial placeholder value `-1.0` across all 600 records.
  - `is_disagreement`: Defaulted to `False`.
- **Verdict**: In strict adherence to project guidelines, **zero tasks are counted as verified**. Real supervised training and gold-standard evaluation remain strictly gated until human annotators execute the workflow prepared below.

---

## 2. Annotation Platform & Workflow Setup

The open-source, local-first platform [Label Studio](https://labelstud.io/) was selected as the human review interface. It allows self-hosted operation with zero network egress, fully preserving data privacy and complying with the prohibition on external AI/cloud APIs.

### 2.1 Interface Configurations (XML)

Two declarative UI configuration files were created under `data/annotation/label_studio/config/`:

#### 1. LegalNER Configuration (`label_studio_ner_config.xml`)
- **8 Canonical Classes**:
  `PERSON`, `ORGANIZATION`, `LOCATION`, `COURT`, `STATUTE`, `SECTION`, `CASE_CITATION`, `DATE`.
- **Offset Preservation**: Binds `<Labels name="label" toName="text">` directly to `<Text name="text" value="$text"/>`.
- **Interactive Editing**: Pre-annotation heuristic suggestions (e.g. dates, courts, sections) render as editable drafts. Reviewers can accept, adjust character boundaries, delete false positives, or highlight missed entities.
- **Reviewer Notes**: Includes `<TextArea name="notes" .../>` for capturing boundary ambiguity, OCR errors, or unusual legal phrasing.

#### 2. Rhetorical Role Classification Configuration (`label_studio_rr_config.xml`)
- **Strictly Single-Label Primary Role**:
  Enforces `choice="single"` radio selection over the 7 canonical classes:
  $$\{\text{FACTS}, \text{ISSUES}, \text{ARGUMENTS}, \text{EVIDENCE}, \text{REASONING}, \text{DECISION}, \text{PROCEDURAL}\}$$
- **Auxiliary Secondary Context**:
  Provides an optional `choice="multiple"` block for documenting secondary communicative functions (e.g., transitional paragraphs where reasoning discusses arguments). Secondary roles are kept separate and excluded from model training loss.
- **Reviewer Notes**: Notes field for recording override justifications and discourse boundaries.

---

## 3. Import-Ready Datasets Generated

The generator script [`scripts/generate_label_studio_imports.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/generate_label_studio_imports.py) processed all task pools and generated standard Label Studio import JSON files under `data/annotation/label_studio/`:

```
data/annotation/label_studio/
├── config/
│   ├── label_studio_ner_config.xml
│   └── label_studio_rr_config.xml
├── ner/
│   ├── ner_gold_annotator_1_import.json    (500 tasks, assigned to Annotator 1)
│   ├── ner_gold_annotator_2_import.json    (500 tasks, assigned to Annotator 2)
│   ├── ner_train_tasks_import.json         (6,960 tasks)
│   ├── ner_val_tasks_import.json           (1,488 tasks)
│   └── ner_test_tasks_import.json          (1,504 tasks)
└── rhetorical_roles/
    ├── rr_gold_annotator_1_import.json     (600 tasks, assigned to Annotator 1)
    ├── rr_gold_annotator_2_import.json     (600 tasks, assigned to Annotator 2)
    ├── rr_train_tasks_import.json          (8,655 tasks)
    ├── rr_val_tasks_import.json            (1,838 tasks)
    └── rr_test_tasks_import.json           (1,870 tasks)
```

**Key Data Guarantees in Import JSONs**:
1. **Exact Offset Alignment**: Suggested spans in `predictions` contain exact `start`, `end`, and `text` offsets matching `text[start:end]`.
2. **Double-Annotation Separation**: Gold files for Annotator 1 and Annotator 2 are partitioned with independent metadata assignments to prevent cross-annotator visibility.
3. **Audit Identifiers**: Every task embeds `example_id`, `document_key`, `split`, and `sampling_stratum` in the `data` block.

---

## 4. Double Annotation, Agreement & Adjudication Engine

### 4.1 Architecture

The double-annotation workflow is implemented in [`src/annotation/agreement.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/agreement.py) and [`src/annotation/adjudication.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/adjudication.py).

```mermaid
flowchart TD
    G["Gold Dataset (Unreviewed)"] --> A1["Annotator 1 Review"]
    G --> A2["Annotator 2 Review (Independent)"]
    A1 --> M["Adjudication Engine (adjudicate_annotations.py)"]
    A2 --> M
    M --> IAA["Compute IAA (Cohen's Kappa / Span F1)"]
    M --> C{"Agreement Check"}
    C -- "Unanimous Match" --> AG["adjudication_status: AGREED<br>review_status: VERIFIED_VALID"]
    C -- "Disagreement" --> DISP["adjudication_status: PENDING_ADJUDICATION<br>is_disagreement: True"]
    DISP --> ADJ["Lead Adjudicator Review"]
    ADJ --> RES["adjudication_status: ADJUDICATED_RESOLVED<br>review_status: VERIFIED_VALID"]
    AG --> VER["Verified Gold Evaluation Set"]
    RES --> VER
    DISP -. "Unresolved Disputes" .-> EX["STRICTLY EXCLUDED<br>from Evaluation Benchmark"]
```

### 4.2 Agreement Metrics

1. **Rhetorical Roles**:
   - **Observed Agreement**: $P_o = \frac{\sum \text{agreed}}{N}$
   - **Chance Agreement**: $P_e = \sum_{c} p_{1, c} \cdot p_{2, c}$
   - **Cohen's Kappa**: $\kappa = \frac{P_o - P_e}{1 - P_e}$
   - **7×7 Confusion Matrix**: Tracks systematic confusions (e.g. `ARGUMENTS` vs. `REASONING`).
   - **Per-Class Dice/F1**: Agreement per individual role.
2. **LegalNER**:
   - **Exact Span Precision, Recall, and F1**: Matches require identical `(start, end, label)`.
   - **Lenient Span F1**: Matches require matching `label` and non-empty character overlap.
   - **Character-Level Cohen's Kappa**: Computes $\kappa$ across all character positions assigned to the 8 entity classes vs. `O` (outside).
   - **Per-Entity Breakdown**: Granular precision/recall/F1 for each of the 8 classes.

### 4.3 Adjudication & Strict Exclusion Rule

- **Unanimous Agreement**: Tasks where `annotator_1 == annotator_2` automatically receive `adjudication_status = "AGREED"` and `review_status = "VERIFIED_VALID"`.
- **Disputes**: Any task where annotators disagree is flagged with `is_disagreement = True`, categorised (e.g. `DISPUTE_REASONING_VS_ARGUMENTS` or boundary mismatch), and marked `PENDING_ADJUDICATION`.
- **Strict Quality Gate**: The filter function `filter_verified_gold_dataset()` **strictly drops any unreviewed or disputed task**. Disputed examples are never allowed into the verified evaluation set without a recorded human adjudicator resolution (`adjudicator_id`, `adjudication_notes`, and `adjudicated_spans` / `adjudicated_primary_label`).

---

## 5. Export and Validation Pipeline

### 5.1 Export Scripts

- [`scripts/export_label_studio_annotations.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/export_label_studio_annotations.py): Ingests completed Label Studio JSON exports, performs programmatic quality audits, and writes clean Parquet datasets.
- [`scripts/adjudicate_annotations.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/adjudicate_annotations.py): Ingests independent double-annotations, runs adjudication, updates gold tables, and exports verified evaluation sets.
- [`scripts/compute_inter_annotator_agreement.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/compute_inter_annotator_agreement.py): Standalone CLI to compute and report IAA.

### 5.2 Automated Validation Rules

Every exported record is audited by [`src/annotation/validation.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/validation.py):
1. **Character Offset Integrity**: Validates `text[start:end] == span_text` for every entity.
2. **Label Conformance**: Flags any label outside the canonical 8 NER or 7 RR classes.
3. **Single-Label Enforcement**: Enforces that verified rhetorical records have exactly one primary label. `UNKNOWN` is strictly forbidden as a verified label.
4. **Document Split Preservation**: Compares `document_key` against `data/training/document_splits.parquet` (2,488 canonical documents).
5. **Zero Cross-Split Leakage**: Verifies that no document appears in more than one split partition (`train ∩ val == 0`, `train ∩ test == 0`, `val ∩ test == 0`).
6. **Duplicate Detection**: Verifies that `example_id` values are unique across all tasks.

---

## 6. Testing & Regression Audit

A comprehensive unit test suite was added to [`tests/annotation/test_label_studio_workflow.py`](file:///Users/angelrao/Desktop/LawLingo/tests/annotation/test_label_studio_workflow.py) (12 tests covering conversions, export parsing, agreement calculation, adjudication, dispute exclusion, and validation).

### Full Test Suite Results:
```bash
python3 -m unittest discover -s tests -p "test_*.py"
----------------------------------------------------------------------
Ran 93 tests in 0.157s

OK
```
- Citation Extractor: 14 / 14 passed
- NER BIO Converter: 5 / 5 passed
- NER Fine-Tuning Pipeline: 6 / 6 passed
- Rhetorical Roles Pipeline: 56 / 56 passed
- **Label Studio Workflow & Adjudication**: **12 / 12 passed**
- **Total Passing Tests**: **93 / 93 (0 failures, 0 regressions)**

---

## 7. Status: Implemented vs. Human Action Required

| Component / Workflow Step | System Implementation Status | Human Action Required |
|:---|:---:|:---|
| **Label Studio UI Configuration** | **DONE** (`.xml` templates created) | Load XML into Label Studio project settings. |
| **Import-Ready Task Datasets** | **DONE** (10 JSON files generated) | Import into Label Studio UI via Data Manager. |
| **Annotation Guidelines & Rules** | **DONE** (Detailed markdown docs) | Annotators read guidelines before starting. |
| **Pre-Annotation Heuristics** | **DONE** (Dates, citations, courts mapped) | Annotators review, correct, and add missing entities (`PERSON`, `ORG`, `LOC`). |
| **Single-Label RR Discipline** | **DONE** (Enforced in XML, adapter, and validator) | Annotators assign exactly 1 primary role per paragraph. |
| **Double-Annotation Gold Setup** | **DONE** (500 NER & 600 RR tasks partitioned) | **Two independent annotators label the tasks.** |
| **Inter-Annotator Agreement (IAA)** | **DONE** (CLI script & math engine implemented) | Run script once human annotations are exported. |
| **Adjudication Engine** | **DONE** (Auto-merger & dispute flagger implemented) | Lead reviewer resolves flagged disputes. |
| **Parquet Exporters & Validators** | **DONE** (Offsets, labels, split leakage checked) | Run export script to generate final training datasets. |

---

## 8. Step-by-Step Operator Runbook

### Step 1: Launch Label Studio Locally
```bash
label-studio start --port 8080 --data-dir ./label_studio_data
```

### Step 2: Create Projects and Import Tasks
- Create LegalNER Project using template `data/annotation/label_studio/config/label_studio_ner_config.xml`.
  - Import `data/annotation/label_studio/ner/ner_gold_annotator_1_import.json` for Annotator 1.
  - Import `data/annotation/label_studio/ner/ner_gold_annotator_2_import.json` for Annotator 2.
- Create Rhetorical Roles Project using template `data/annotation/label_studio/config/label_studio_rr_config.xml`.
  - Import `data/annotation/label_studio/rhetorical_roles/rr_gold_annotator_1_import.json` for Annotator 1.
  - Import `data/annotation/label_studio/rhetorical_roles/rr_gold_annotator_2_import.json` for Annotator 2.

### Step 3: Execute Human Review
Annotators independently review their queues. Annotators for NER add missing `PERSON`, `ORGANIZATION`, and `LOCATION` spans. Annotators for Rhetorical Roles select the primary role for each paragraph.

### Step 4: Export Completed Annotations from Label Studio
Export each project as `JSON` (e.g. `ner_gold_ann1.json`, `ner_gold_ann2.json`, `rr_gold_ann1.json`, `rr_gold_ann2.json`).

### Step 5: Calculate Agreement & Run Adjudication
```bash
# Calculate Rhetorical Roles Agreement
python3 scripts/compute_inter_annotator_agreement.py \
  --task rr \
  --ann1 data/annotation/completed/rr_gold_ann1.json \
  --ann2 data/annotation/completed/rr_gold_ann2.json \
  --output data/reports/rr_gold_iaa_report.json

# Merge and auto-adjudicate
python3 scripts/adjudicate_annotations.py \
  --task rr \
  --ann1 data/annotation/completed/rr_gold_ann1.json \
  --ann2 data/annotation/completed/rr_gold_ann2.json \
  --output_gold data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet \
  --output_verified data/annotation/verified/rr_verified_gold_test.parquet
```

### Step 6: Export Verified Training & Validation Sets
```bash
python3 scripts/export_label_studio_annotations.py \
  --task rr \
  --input data/annotation/completed/rr_train_completed.json \
  --output_parquet data/annotation/verified/rr_train_verified.parquet \
  --report data/reports/rr_train_validation_report.json
```
Once `rr_train_verified.parquet` contains human-verified records, production fine-tuning (`scripts/train_rhetorical_roles.py`) will automatically pass the prerequisite check and begin model training.

