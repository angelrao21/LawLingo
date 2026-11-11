# LawLingo — Controlled Human Annotation Pilot Readiness Report

**Date**: 2026-11-02  
**Author**: Senior ML Engineer & Data Auditor  
**Project**: LawLingo Legal Intelligence Framework  
**Scope**: End-to-End Pilot Preparation for LegalNER (30 Tasks) and Rhetorical Roles (30 Tasks)  

---

## 1. Executive Summary & Verification of Label Studio Setup

A complete audit and verification of the Label Studio platform configuration was executed. Both task schemas, XML interfaces, and JSON import datasets are verified and ready for human review.

| Component | Target File | Verification Check | Status |
|:---|:---|:---|:---:|
| **LegalNER XML Template** | [`data/annotation/label_studio/config/label_studio_ner_config.xml`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/label_studio/config/label_studio_ner_config.xml) | Strictly valid XML; 8 colored entity labels (`PERSON`, `ORGANIZATION`, `LOCATION`, `COURT`, `STATUTE`, `SECTION`, `CASE_CITATION`, `DATE`); textarea notes field. | **VERIFIED** |
| **Rhetorical Roles XML Template** | [`data/annotation/label_studio/config/label_studio_rr_config.xml`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/label_studio/config/label_studio_rr_config.xml) | Strictly valid XML; single-label radio buttons over the 7 canonical classes; secondary roles block; textarea notes field. | **VERIFIED** |
| **NER Pilot Import Files** | `data/annotation/label_studio/pilot/ner_pilot_annotator_1.json`<br>`data/annotation/label_studio/pilot/ner_pilot_annotator_2.json` | 30 stratified tasks per file; exact character offsets in suggestions; distinct `assigned_annotator` targets. | **VERIFIED** |
| **RR Pilot Import Files** | `data/annotation/label_studio/pilot/rr_pilot_annotator_1.json`<br>`data/annotation/label_studio/pilot/rr_pilot_annotator_2.json` | 30 stratified tasks per file; single-label draft choices; distinct `assigned_annotator` targets. | **VERIFIED** |
| **Independence Guarantee** | Cross-Annotator Visibility | Annotator 1 and Annotator 2 receive independent JSON files with matching task IDs and identical text, ensuring zero visibility into each other's work. | **VERIFIED** |
| **Suggestion Status** | Heuristic Pre-Annotations | Stored under `predictions` block (draft suggestions), never in `annotations` (ground truth). | **VERIFIED** |

---

## 2. Controlled Pilot Sampling & Stratification

A controlled pilot of **30 LegalNER tasks** and **30 Rhetorical Role tasks** was sampled from the gold evaluation subsets using [`scripts/prepare_pilot_dataset.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/prepare_pilot_dataset.py).

### 2.1 LegalNER Pilot Composition (30 Tasks)
- **Year Stratification**: 10 from 2023, 10 from 2024, 10 from 2025.
- **Heuristic Stratification**:
  - 15 from `RAW_UNLABELLED` (clean sentences requiring annotators to extract all entities from scratch).
  - 15 from `PROVISIONAL_SUGGESTIONS` (sentences with draft heuristic suggestions for testing correction and deletion).
- **Assigned Copies**:
  - Annotator 1: `data/annotation/label_studio/pilot/ner_pilot_annotator_1.json` (30 tasks)
  - Annotator 2: `data/annotation/label_studio/pilot/ner_pilot_annotator_2.json` (30 tasks)
  - Manifest: `data/annotation/label_studio/pilot/ner_pilot_manifest.json`

### 2.2 Rhetorical Roles Pilot Composition (30 Tasks)
- **Year Stratification**: 10 from 2023, 10 from 2024, 10 from 2025.
- **Position Stratification**: 6 from paragraph position 0, 6 from position 1, 6 from position 2, 6 from position 3, 6 from position 4.
- **Balanced Grid**: Exactly 2 tasks per $(\text{Year} \times \text{Position})$ stratum across all 15 cells.
- **Assigned Copies**:
  - Annotator 1: `data/annotation/label_studio/pilot/rr_pilot_annotator_1.json` (30 tasks)
  - Annotator 2: `data/annotation/label_studio/pilot/rr_pilot_annotator_2.json` (30 tasks)
  - Manifest: `data/annotation/label_studio/pilot/rr_pilot_manifest.json`

> [!IMPORTANT]
> **Strict Non-Fabrication Rule**: Neither annotations nor agreement scores have been fabricated. All 30 tasks in the pilot files remain unannotated, awaiting genuine review by two human legal annotators.

---

## 3. End-to-End Workflow Testing & Verification

The post-annotation processing lifecycle was tested through a dedicated test suite ([`tests/annotation/test_end_to_end_pilot_workflow.py`](file:///Users/angelrao/Desktop/LawLingo/tests/annotation/test_end_to_end_pilot_workflow.py)).

### 3.1 Tested Workflow Components

1. **JSON Export Ingestion**:
   - `parse_label_studio_ner_export()` parses completed NER annotations, validates exact character offsets, and strips invalid labels.
   - `parse_label_studio_rr_export()` parses completed rhetorical classifications and strictly enforces single-label primary role assignment.
2. **Inter-Annotator Agreement (IAA) Computation**:
   - Tested on paired outputs: calculates Cohen's Kappa, observed agreement ($P_o$), chance agreement ($P_e$), exact span match $F_1$, and boundary-lenient $F_1$.
3. **Disagreement Detection & Adjudication**:
   - Tested agreement detection: unanimous tasks are auto-marked `adjudication_status = "AGREED"`.
   - Tested disagreement detection: conflicting labels (e.g. `FACTS` vs `ARGUMENTS`) are flagged with `is_disagreement = True` and marked `PENDING_ADJUDICATION`.
   - Tested dispute resolution: adjudicator decisions are merged and marked `ADJUDICATED_RESOLVED`.
4. **Dispute Exclusion Gate**:
   - `filter_verified_gold_dataset()` was verified to strictly drop unadjudicated disputes from verified evaluation datasets.
5. **Quality Constraint Auditing**:
   - `validate_ner_records()` and `validate_rr_records()` were verified to check character offsets, canonical labels, document split consistency, and zero cross-split leakage.

---

## 4. Training Readiness Verification

To confirm whether completed pilot annotations can be fed into model training without pipeline errors, the verified records were passed into the production dataset classes:

```python
# Rhetorical Roles Sequence Classification
rr_dataset = RhetoricalRoleDataset(records=verified_rr, tokenizer=tok, strict_verified_only=True)
# Result: Successfully created 2 PyTorch sequence classification tensors (input_ids, attention_mask, label).
# PrerequisiteError: NOT raised because verified records were provided!

# LegalNER Token Classification
ner_dataset = LegalNERDataset(records=verified_ner, tokenizer=tok, strict_verified_only=True)
# Result: Successfully created 1 PyTorch token classification tensor with exact BIO token label alignments.
# PrerequisiteError: NOT raised because verified records were provided!
```

**Training Safety**:
- When passed unverified data $\to$ Both datasets halt immediately with `PrerequisiteError` (exit code 2).
- When passed human-verified data $\to$ Both datasets construct PyTorch tensors smoothly and are ready for training.
- **Production training was NOT started**, preserving all existing model checkpoints and computing resources.

---

## 5. Human Annotation Checklist for Pilot Execution

### For Annotator 1 and Annotator 2 (Independent Review)
- [ ] **Setup**: Import assigned pilot file (`*_pilot_annotator_1.json` or `*_pilot_annotator_2.json`) into your Label Studio project.
- [ ] **Independence**: Do not discuss tasks or compare screens with the other annotator during review.
- [ ] **LegalNER Pilot (30 tasks)**:
  - [ ] Add missing individuals, judges, advocates, litigants (`PERSON`).
  - [ ] Add missing companies, departments, tribunals (`ORGANIZATION`).
  - [ ] Add missing cities, states, geographic locations (`LOCATION`).
  - [ ] Verify heuristic suggestions (courts, sections, statutes, dates).
  - [ ] Ensure entity boundaries do not include trailing punctuation (commas, periods) unless part of the citation.
  - [ ] Record any ambiguous phrasing or OCR artifacts in the Notes field.
- [ ] **Rhetorical Roles Pilot (30 tasks)**:
  - [ ] Read the full paragraph in context of the judgment.
  - [ ] Select **exactly one** primary role representing the dominant communicative purpose of the paragraph.
  - [ ] If secondary functions exist (e.g., transition between evidence and reasoning), select auxiliary secondary roles in Block 2.
  - [ ] Note reasons for difficult classifications in Block 3.
- [ ] **Completion**: Click **Submit** on all 30 tasks and export project as **JSON**.

### For Lead Adjudicator
- [ ] Ingest Annotator 1 and Annotator 2 export files using `compute_inter_annotator_agreement.py`.
- [ ] Review Cohen's Kappa and confusion matrix.
- [ ] Ingest merged output from `adjudicate_annotations.py`.
- [ ] Review flagged disputes (`is_disagreement = True`) and provide final decisions.
- [ ] Run `export_label_studio_annotations.py` to produce final verified Parquet sets.

---

## 6. Exact Operator Commands

### Step 1: Launch Local Label Studio
```bash
label-studio start --port 8080 --data-dir ./label_studio_data
```

### Step 2: Import Pilot Tasks
- Create LegalNER Project using template:  
  `data/annotation/label_studio/config/label_studio_ner_config.xml`  
  - Import `data/annotation/label_studio/pilot/ner_pilot_annotator_1.json` into Project 1.
  - Import `data/annotation/label_studio/pilot/ner_pilot_annotator_2.json` into Project 2.
- Create Rhetorical Roles Project using template:  
  `data/annotation/label_studio/config/label_studio_rr_config.xml`  
  - Import `data/annotation/label_studio/pilot/rr_pilot_annotator_1.json` into Project 1.
  - Import `data/annotation/label_studio/pilot/rr_pilot_annotator_2.json` into Project 2.

### Step 3: Compute Inter-Annotator Agreement (Post-Human Export)
```bash
# Rhetorical Roles Agreement
python3 scripts/compute_inter_annotator_agreement.py \
  --task rr \
  --ann1 data/annotation/completed/rr_pilot_ann1.json \
  --ann2 data/annotation/completed/rr_pilot_ann2.json \
  --output data/reports/rr_pilot_iaa_report.json

# LegalNER Span Agreement
python3 scripts/compute_inter_annotator_agreement.py \
  --task ner \
  --ann1 data/annotation/completed/ner_pilot_ann1.json \
  --ann2 data/annotation/completed/ner_pilot_ann2.json \
  --output data/reports/ner_pilot_iaa_report.json
```

### Step 4: Run Adjudication & Export Verified Evaluation Subset
```bash
# Rhetorical Roles Adjudication
python3 scripts/adjudicate_annotations.py \
  --task rr \
  --ann1 data/annotation/completed/rr_pilot_ann1.json \
  --ann2 data/annotation/completed/rr_pilot_ann2.json \
  --resolutions data/annotation/adjudication_pilot_rr_resolutions.json \
  --output_gold data/annotation/verified/rr_pilot_adjudicated_gold.parquet \
  --output_verified data/annotation/verified/rr_pilot_verified_eval.parquet

# LegalNER Adjudication
python3 scripts/adjudicate_annotations.py \
  --task ner \
  --ann1 data/annotation/completed/ner_pilot_ann1.json \
  --ann2 data/annotation/completed/ner_pilot_ann2.json \
  --resolutions data/annotation/adjudication_pilot_ner_resolutions.json \
  --output_gold data/annotation/verified/ner_pilot_adjudicated_gold.parquet \
  --output_verified data/annotation/verified/ner_pilot_verified_eval.parquet
```

---

## 7. Audit Conclusion & Operational Status

The controlled annotation pilot infrastructure is complete, verified, and test-covered (95 passing unit tests). All files are staged and ready. The system is paused at the human review boundary, strictly complying with the requirement that no labels, annotations, or agreement metrics are fabricated.

