# LawLingo: Dataset Readiness Audit Report for Supervised Training

**Date**: November 1, 2026  
**Candidate Models Planned**:
1. **LegalNER**: Token classification (Candidate: `law-ai/InLegalBERT` vs baseline encoders)
2. **Rhetorical Role Classification**: Sequence classification (Candidate: `law-ai/InLegalBERT` vs baseline encoders)

---

## 1. Executive Summary & Readiness Verdict

| Dataset | Total Records | Ground-Truth Verified Rows | Provisional / Weak Labels | Unlabelled / Unknown Rows | Ready for Supervised Training? |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **LegalNER** (`ner_annotations.parquet`) | 9,952 | **0 (0.00%)** | 3,685 (37.03%) | 6,267 (62.97%) | ❌ **NOT READY** |
| **Rhetorical Roles** (`rhetorical_roles.parquet`) | 12,363 | **0 (0.00%)** | 34 (0.28%) | 12,329 (99.72%) | ❌ **NOT READY** |

### Key Findings
1. **Zero Verified Ground Truth**: Neither dataset contains human-annotated or gold-standard verified labels.
2. **False Negative Risk in LegalNER**: The 3,685 provisional NER rows were generated via automated regular expressions covering only 5 entity types (`STATUTE`, `SECTION`, `COURT`, `DATE`, `CASE_CITATION`). Incomplete extraction means unlabelled true legal entities (e.g. `PERSON` judges/advocates, uncaptured sections, and acts) will be treated as background tokens (`O`), teaching the model to ignore valid legal entities.
3. **Severe Class Collapse in Rhetorical Roles**: 99.72% of paragraphs are labelled `UNKNOWN`. The remaining 34 paragraphs represent only 2 roles (`DECISION`: 33, `FACTS`: 1), with 0 examples for `ISSUES`, `ARGUMENTS`, `REASONING`, `EVIDENCE`, or `PROCEDURAL`.
4. **Split Integrity is Pristine**: The underlying split design (`document_splits.parquet`) and document mapping (`source_lookup.parquet`) across all 2,488 Supreme Court judgments are 100% consistent with **zero cross-split leakage**.

---

## 2. Dataset Schemas & Column Types

### 2.1. `data/training/ner_annotations.parquet`
- **Total Records**: 9,952 rows
- **Schema**:
  - `example_id`: `large_string` (e.g. `ner_2023_INSC_1004_s0002`)
  - `document_key`: `large_string` (Foreign key to `source_lookup.parquet`)
  - `text`: `large_string` (Sentence-level legal text snippet)
  - `entity_spans`: `large_string` (JSON-encoded list of character offset dictionaries)
  - `entity_count`: `int64` (Number of spans detected)
  - `annotation_status`: `large_string`
  - `split`: `large_string` (`train`, `val`, `test`)

### 2.2. `data/training/rhetorical_roles.parquet`
- **Total Records**: 12,363 rows
- **Schema**:
  - `example_id`: `large_string` (e.g. `rr_2023_INSC_1004_p0000`)
  - `document_key`: `large_string` (Foreign key to `source_lookup.parquet`)
  - `text`: `large_string` (Paragraph-level legal text chunk)
  - `label`: `large_string` (Classification target)
  - `annotation_status`: `large_string`
  - `split`: `large_string` (`train`, `val`, `test`)

### 2.3. `data/training/document_splits.parquet`
- **Total Records**: 2,488 rows
- **Schema**:
  - `document_key`: `large_string` (Primary key)
  - `year`: `int64` (Calendar year: 2023, 2024, 2025)
  - `split`: `large_string` (`train`, `val`, `test`)

### 2.4. `data/processed/source_lookup.parquet`
- **Total Records**: 2,488 rows
- **Schema**:
  - `document_key`: `large_string` (Primary key)
  - `case_id`: `large_string`
  - `case_name`: `large_string`
  - `citation`: `large_string`
  - `petitioner`: `large_string`
  - `respondent`: `large_string`
  - `judgment_year`: `int64`
  - `decision_date`: `large_string`
  - `judge`: `large_string`
  - `disposal_nature`: `large_string`
  - `court`: `large_string`
  - `source_pdf_path`: `large_string`
  - `source_text_path`: `large_string`
  - `connected_records_count`: `int64`

---

## 3. Label & Annotation Status Distributions

### 3.1. LegalNER Status & Entity Distributions
- **Annotation Status**:
  - `UNLABELLED_READY_FOR_ANNOTATION`: 6,267 rows (62.97%)
  - `PROVISIONAL_HEURISTIC_UNVERIFIED`: 3,685 rows (37.03%)
  - `VERIFIED_GROUND_TRUTH`: 0 rows (0.00%)
- **Entity Count per Example**:
  - 0 entities: 6,267 rows (63.0%)
  - 1 entity: 2,329 rows (23.4%)
  - 2 entities: 880 rows (8.8%)
  - 3 entities: 338 rows (3.4%)
  - 4+ entities: 138 rows (1.4%)
- **Entity Type Frequency (across 5,721 extracted spans)**:
  - `STATUTE`: 1,620 (28.32%)
  - `SECTION`: 1,612 (28.18%)
  - `COURT`: 1,488 (26.01%)
  - `DATE`: 950 (16.61%)
  - `CASE_CITATION`: 51 (0.89%)
  - *Missing from schema*: `PERSON` (0), `ORGANIZATION` (0), `LOCATION` (0).

### 3.2. Rhetorical Roles Status & Label Distributions
- **Annotation Status**:
  - `UNLABELLED_FOR_REVIEW`: 12,329 rows (99.72%)
  - `PROVISIONAL_STRUCTURAL_HEADER`: 34 rows (0.28%)
  - `VERIFIED_GROUND_TRUTH`: 0 rows (0.00%)
- **Label Breakdown**:
  - `UNKNOWN`: 12,329 rows (99.72%)
  - `DECISION`: 33 rows (0.27%)
  - `FACTS`: 1 row (0.01%)
  - `ISSUES`: 0 rows (0.00%)
  - `ARGUMENTS`: 0 rows (0.00%)
  - `REASONING`: 0 rows (0.00%)
  - `EVIDENCE`: 0 rows (0.00%)
  - `PROCEDURAL`: 0 rows (0.00%)

---

## 4. Inspection of Representative Examples

### 4.1. LegalNER Examples
* **Example A: Provisional Heuristic (`PROVISIONAL_HEURISTIC_UNVERIFIED`)**
  - **ID**: `ner_2023_INSC_1006_s0003` (`test` split)
  - **Text**: `"High Court whether justifi ed in dismissing the bail application of the appellant seeking bail in connection with the said Complaint Case bearing ECIR No. arising out of the FIR registered for off ence u/s.13(2) r/w 13(1)(d), Prevention of Corruption Act, 1988 and u/s.120B r/w ss.420, 465, 467, 468, 471, IPC."`
  - **Extracted Spans**:
    - `[0, 10, 'COURT', 'High Court']`
    - `[226, 260, 'STATUTE', 'Prevention of Corruption\nAct, 1988']`
  - **Inspection Analysis**: While the two captured spans are character-exact, the heuristics completely overlooked:
    - `u/s.13(2) r/w 13(1)(d)` (`SECTION`)
    - `u/s.120B` (`SECTION`)
    - `ss.420, 465, 467, 468, 471` (`SECTION`)
    - `IPC` (`STATUTE`)
    If fed into token classification, standard tokenizers would map all of these legitimate legal provisions to the negative label `O`, causing model performance degradation.

* **Example B: Unlabelled Sentence (`UNLABELLED_READY_FOR_ANNOTATION`)**
  - **ID**: `ner_2023_INSC_1004_s0001` (`train` split)
  - **Text**: `"RAVIKUMAR AND SANJAY KUMAR, JJ.]\nHEADNOTES\nIssue for consideration: Suit fi led by the appellant (then a minor) through his guardian claiming right and title over the properties of late ‘V’, who as per his claim had adopted him, under a registered Will."`
  - **Spans**: `[]`
  - **Inspection Analysis**: Named judges (`RAVIKUMAR`, `SANJAY KUMAR`) should be annotated as `PERSON`, but because heuristic patterns were restrictive, the sentence was dumped as empty.

### 4.2. Rhetorical Role Examples
* **Example C: Provisional Header (`PROVISIONAL_STRUCTURAL_HEADER`)**
  - **ID**: `rr_2023_INSC_1008_p0004` (`train` split)
  - **Label**: `DECISION`
  - **Text**: `"Held: Art. 39A which deals with equal justice and free legal aid can be construed to be a specie of Art 21 – Citizen must be provided a just adjudicatory forum to agitate his grievance..."`
  - **Inspection Analysis**: The paragraph was assigned `DECISION` solely because it matched the regex prefix `Held:`. No semantic analysis was applied.

* **Example D: Unlabelled Paragraph (`UNLABELLED_FOR_REVIEW`)**
  - **ID**: `rr_2023_INSC_1004_p0001` (`train` split)
  - **Label**: `UNKNOWN`
  - **Text**: `"was familiar with the signature of either of the attesting witnesses and who could vouch for the same or produce an admitted signature before the Trial Court – Will not proved in accordance with law..."`
  - **Inspection Analysis**: This paragraph contains factual evidentiary analysis (`EVIDENCE` or `REASONING`), but remains `UNKNOWN` awaiting human expert classification.

---

## 5. Granularity and Span Quality Check

### 5.1. LegalNER Span Integrity
- **Span Extraction Check**:
  - Total Spans Checked: 5,721
  - JSON parse errors: 0
  - Inverted or negative offsets (`start >= end` or `start < 0`): 0
  - Out of bounds (`end > len(text)`): 0
  - Overlapping spans: 0
  - Character match precision (`text[start:end] == span['text']`): **5,721 / 5,721 (100.0%)**
- **Span Format**: Spans are character-level offsets. They are **not** token indices. Token classification fine-tuning with `InLegalBERT` will require converting character spans to token-level B-I-O labels aligned with the Hugging Face Fast Tokenizer offset mapping.
- **Granularity**: Text length ranges from 40 to 500 characters (mean 157.8 chars, median 103 chars; mean 26.0 words). This represents well-bounded sentence and sub-sentence units.

### 5.2. Rhetorical Roles Text Properties
- **Granularity**: Text length ranges from 81 to 1500 characters (mean 1487.7 chars, median 1500 chars; mean 246.8 words).
- **Format**: Texts are paragraph chunks truncated/bounded at 1,500 characters. They are appropriate for transformer sequence classification (fitting comfortably inside a 512-token InLegalBERT sequence window with truncation/sliding window).

---

## 6. Document-Level Split Coverage & Leakage Analysis

| Split | Assigned Documents | % of Docs | LegalNER Examples | Rhetorical Roles Examples | Overlap Across Splits |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Train** | 1,740 | 69.94% | 6,960 | 8,655 | 0 |
| **Validation** | 372 | 14.95% | 1,488 | 1,838 | 0 |
| **Test** | 376 | 15.11% | 1,504 | 1,870 | 0 |
| **Total** | **2,488** | **100.0%** | **9,952** | **12,363** | **0** |

- **Document Coverage**: Exactly 2,488 unique judgments exist across `source_lookup.parquet`, `document_splits.parquet`, `ner_annotations.parquet`, and `rhetorical_roles.parquet`.
- **Temporal Stratification**: The 70/15/15 ratio is strictly preserved within each calendar year:
  - 2023: 594 Train, 127 Val, 128 Test (Total: 849)
  - 2024: 521 Train, 111 Val, 113 Test (Total: 745)
  - 2025: 625 Train, 134 Val, 135 Test (Total: 894)
- **Data Leakage Check**:
  - $\text{Train} \cap \text{Val} = \emptyset$ (0 documents)
  - $\text{Train} \cap \text{Test} = \emptyset$ (0 documents)
  - $\text{Val} \cap \text{Test} = \emptyset$ (0 documents)
  - Every row's assigned `split` matches `document_splits.parquet` with 100% agreement. There is zero document-level data leakage.

---

## 7. Usable Labelled Examples Count

### 7.1. Usable for Supervised Token Classification (LegalNER)
- **Verified Ground Truth Examples**: **0**
- **Provisional Weakly-Labelled Examples**: **3,685** (2,546 Train, 586 Val, 553 Test)
  - *Risk*: Cannot be safely used for supervised training without negative label filtering or entity completion, as missing entities will be reinforced as background negatives.

### 7.2. Usable for Supervised Sequence Classification (Rhetorical Roles)
- **Verified Ground Truth Examples**: **0**
- **Provisional Weakly-Labelled Examples**: **34** (27 Train, 4 Val, 3 Test)
  - *Risk*: A multi-class model cannot be trained or validated on 34 examples spanning only 2 categories (`DECISION`: 33, `FACTS`: 1).

---

## 8. Required Annotation Roadmap Before Training

To enable robust, peer-reviewable supervised training of `law-ai/InLegalBERT` and comparative baselines, the following annotation steps must be completed:

### Phase 1: LegalNER Annotation Campaign
1. **Tooling Setup**: Import `ner_annotations.parquet` into an annotation tool (e.g. Doccano, Label Studio, or Prodigy).
2. **Entity Expansion**: Annotate missing core entities (`PERSON`, `ORGANIZATION`, `LOCATION`, and comprehensive `SECTION` / `STATUTE` coverage).
3. **Verification of Heuristic Records**: Review the 3,685 provisional rows to complete unextracted spans.
4. **Validation Test Set**: Establish a gold-standard set of at least 500 double-annotated test sentences with inter-annotator agreement (IAA) metrics (Cohen's Kappa > 0.85).

### Phase 2: Rhetorical Role Annotation Campaign
1. **Taxonomy Adoption**: Adopt the standard Indian Supreme Court rhetorical role schema (7 classes: `FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`).
2. **Stratified Sampling**: Sample a balanced set of 2,000–3,000 paragraphs across the 12,329 unlabelled chunks.
3. **Multi-Annotator Coding**: Conduct double-blind annotation with legal experts on a subset to measure Fleiss' Kappa.
4. **Benchmark Set**: Construct balanced validation (300 paragraphs) and test (300 paragraphs) partitions before training.

