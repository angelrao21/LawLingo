# LawLingo LegalNER Human Review Annotation Preparation Report

**Date**: November 1, 2026  
**Module**: Legal Named Entity Recognition (Token Classification)  
**Target Candidate**: `law-ai/InLegalBERT` & Transformer Baselines  
**Output Directory**: [`data/annotation/ner/`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner)

---

## 1. Executive Summary

In preparation for training legal token classification models on the LawLingo corpus, we have constructed a human-in-the-loop review workflow for Indian Supreme Court judgments. 

### Key Highlights
1. **Canonical 8 Legal Entity Classes**: Full coverage for `PERSON`, `ORGANIZATION`, `LOCATION`, `COURT`, `STATUTE`, `SECTION`, `CASE_CITATION`, and `DATE`.
2. **Strict Offset Precision**: All 5,721 heuristic spans were validated against sentence texts, confirming **100.0% exact string slice match** ($\text{text}[\text{start}:\text{end}] == \text{span}[\text{'text'}])$ with zero offset clipping or inverted boundaries.
3. **Provisional Suggestions vs. Verified Ground Truth**: Heuristic spans are retained strictly as non-binding suggestions (`suggested_spans`). All verified spans (`verified_entity_spans`) are initially empty (`"[]"`), guaranteeing zero contamination of unverified regexes into supervised training data.
4. **Fast Tokenizer BIO Support**: Created [`src/annotation/ner_bio_converter.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/ner_bio_converter.py) with automated conversion between character spans and token-level `B-I-O` tags using Hugging Face Fast Tokenizer offset mappings, complete with exact round-trip reconstruction tests.
5. **Zero Split Leakage**: Judgment-level splits from [`data/training/document_splits.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/training/document_splits.parquet) (Train 1,740 / Val 372 / Test 376 docs) are strictly preserved with **0 document overlap**.
6. **Gold-Standard Double-Annotation Package**: 500 test sentences (250 with provisional suggestions, 250 unlabelled) were sampled and formatted with dual-annotator and adjudication tracking slots for Inter-Annotator Agreement (Cohen's Kappa / Span F1) measurement.

---

## 2. Inventory of Exported Files

All annotation-ready assets have been exported under [`data/annotation/ner/`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner):

| File | Format | Records | Size | Description |
| :--- | :--- | :--- | :--- | :--- |
| [`ner_annotation_pool.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_annotation_pool.parquet) | Parquet | **9,952** | 1.18 MB | Complete human-review pool preserving all original metadata and review fields. |
| [`ner_train_tasks.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_train_tasks.parquet) | Parquet | **6,960** | 825.0 KB | Train split review partition (1,740 judgments). |
| [`ner_val_tasks.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_val_tasks.parquet) | Parquet | **1,488** | 190.8 KB | Validation split review partition (372 judgments). |
| [`ner_test_tasks.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_test_tasks.parquet) | Parquet | **1,504** | 190.5 KB | Test split review partition (376 judgments). |
| [`ner_gold_test_double_annotation.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_gold_test_double_annotation.parquet) | Parquet | **500** | 87.7 KB | Stratified gold-standard test set with dual-annotator and adjudication fields. |
| [`ner_gold_test_double_annotation.jsonl`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_gold_test_double_annotation.jsonl) | JSONL | **500** | 580.5 KB | Standard JSON Lines export ready for direct import into Label Studio, Doccano, or Prodigy. |
| [`ner_gold_test_double_annotation_manifest.json`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_gold_test_double_annotation_manifest.json) | JSON | — | 0.9 KB | Dataset metadata, stratum counts, and agreement metric targets. |
| [`ner_annotation_sample_preview.json`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ner_annotation_sample_preview.json) | JSON | 6 | 6.1 KB | Human-readable inspection preview covering both suggested and unlabelled items. |
| [`ANNOTATION_GUIDELINES.md`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ANNOTATION_GUIDELINES.md) | Markdown | — | 14.5 KB | Comprehensive guidelines covering definitions, boundary rules, and legal examples for all 8 entity classes. |
| [`ANNOTATION_SCHEMA.json`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/ner/ANNOTATION_SCHEMA.json) | JSON Schema | — | 3.2 KB | Formal Draft-07 JSON Schema enforcing review records and span dictionaries. |

---

## 3. Review Task Schema & Fields

Each record in the review pool contains both the immutable provenance fields and the mutable review fields:

### 3.1 Provenance Fields (Preserved Exactly)
* `example_id`: Unique record identifier (e.g. `ner_2023_INSC_1004_s0002`).
* `document_key`: Foreign key to `source_lookup.parquet` (e.g. `2023_INSC_1004`).
* `text`: Raw judgment sentence.
* `existing_entity_spans`: JSON string of raw heuristics (`[]` or `[{"start": 0, "end": 10, "label": "COURT", "text": "High Court"}]`).
* `annotation_status`: Provenance status (`PROVISIONAL_HEURISTIC_UNVERIFIED` or `UNLABELLED_READY_FOR_ANNOTATION`).
* `split`: Judgment-level partition (`train`, `val`, `test`).

### 3.2 Suggestion Fields (Read-Only Hints for Reviewers)
* `suggested_spans`: Clean JSON string of suggested spans presented in the annotation UI.
* `is_heuristic_suggestion`: Boolean flag (`True` if heuristic suggestions exist; `False` if unlabelled).
* `suggested_entity_count`: Integer count of suggestions.

### 3.3 Verification Fields (Human Annotator Deliverables)
* `verified_entity_spans`: Initialized to `"[]"`. Annotators record confirmed spans here.
* `verified_entity_count`: Initialized to `0`.
* `annotator_id`: Identifier of the reviewing lawyer/annotator (e.g. `annotator_1`).
* `review_status`: Lifecycle status:
  * `PENDING_REVIEW` (Default)
  * `IN_REVIEW`
  * `ACCEPTED_AS_SUGGESTED`
  * `CORRECTED_SPANS`
  * `ADDED_NEW_ENTITIES`
  * `REJECTED_FALSE_POSITIVES`
  * `VERIFIED_EMPTY`
  * `FLAGGED_FOR_ADJUDICATION`
* `annotation_notes`: Free-text field for recording ambiguities, OCR anomalies, or legal rationales.
* `review_timestamp`: ISO 8601 timestamp upon completion.

---

## 4. Entity Taxonomy & Boundary Rules Summary

| Class | Definition | Boundary & Normalization Rules | Supreme Court Examples |
| :--- | :--- | :--- | :--- |
| `PERSON` | Judges, advocates, litigants, witnesses, accused. | Exclude titles (`Hon'ble`, `Mr.`, `Dr.`, `Advocate`). Include `Justice [Name]` when tightly bound. Exclude `(Dead, through LRs.)`. | `Justice C.T. Ravikumar`, `Kapil Sibal`, `Moturu Nalini Kanth` |
| `ORGANIZATION` | Government ministries, agencies, corporations, banks, commissions. | Tag complete institutional name. Exclude Courts (use `COURT`). Territorial state as party (`State of Andhra Pradesh`) $\to$ `ORGANIZATION`. | `Enforcement Directorate`, `State Bank of India`, `Bar Council of India` |
| `LOCATION` | States, districts, cities, towns, international jurisdictions. | Exclude court jurisdictions (`High Court of Judicature at Madras` is strictly `COURT`). | `Guntur District`, `Maharashtra`, `New Delhi`, `Singapore` |
| `COURT` | Apex court, High Courts, subordinate district courts, tribunals. | Include complete judicial designation. Includes `this Court` (when capitalized for Supreme Court). | `Supreme Court of India`, `High Court of Judicature at Madras`, `Trial Court` |
| `STATUTE` | Acts of Parliament, state codes, constitutions, ordinances, rules. | Include the enactment year if in official title. Include standard abbreviations (`IPC`, `CrPC`, `PMLA`). Exclude prepositions. | `Prevention of Corruption Act, 1988`, `Indian Penal Code, 1860`, `PMLA` |
| `SECTION` | Statutory provisions, sections, articles, clauses, procedural rules. | Include prefix (`Section 302`, `Article 21`, `Order VII Rule 11`, `u/s. 120B`, `ss. 420, 465`). | `Section 302`, `Article 21`, `u/s. 13(2)`, `Order VII Rule 11` |
| `CASE_CITATION` | Published reporter citations, neutral citations, law journals. | Include enclosing brackets if standard reporter style. Exclude party names (case names). | `2023 INSC 1004`, `[2023] 16 S.C.R. 872`, `(2014) 15 SCC 578` |
| `DATE` | Pronouncement dates, order dates, event dates. | Full or specific calendar dates. Exclude statute enactment years (`1988` in Act title) or reporter volume years. | `NOVEMBER 20, 2023`, `20.11.2023`, `15th August 1947` |

---

## 5. Gold-Standard Test Set & Double-Annotation Setup

To ensure academic and legal rigor, a **500-example gold test set** was sampled from the `test` split (`data/annotation/ner/ner_gold_test_double_annotation.parquet` and `.jsonl`):
* **Stratified Balance**:
  * 250 examples with provisional suggestions (to audit precision, span boundary adjustment, and false positive rejection).
  * 250 unlabelled examples (to evaluate recall and from-scratch extraction of judges, advocates, and omitted statutes).
* **Double-Annotation Fields**:
  * `annotator_1_spans`, `annotator_1_id`, `annotator_1_status`, `annotator_1_notes`
  * `annotator_2_spans`, `annotator_2_id`, `annotator_2_status`, `annotator_2_notes`
  * `adjudicated_spans`, `adjudicator_id`, `adjudication_status`, `adjudication_notes`
  * `iaa_cohen_kappa`: Target $\ge 0.85$
  * `iaa_span_f1`: Target $\ge 0.80$

---

## 6. Fast Tokenizer BIO Tagging Conversion

The module [`src/annotation/ner_bio_converter.py`](file:///Users/angelrao/Desktop/LawLingo/src/annotation/ner_bio_converter.py) provides tokenization and alignment utilities:
1. `convert_spans_to_bio(text, spans, tokenizer, ...)`: Converts character spans into token-level `B-I-O` tags aligned via fast tokenizer `offset_mapping`.
2. `reconstruct_spans_from_bio(text, tokens, bio_tags, offset_mapping)`: Inverts BIO tags back to character spans, guaranteeing mathematical round-trip consistency.
3. Unit tests in [`tests/annotation/test_ner_bio_converter.py`](file:///Users/angelrao/Desktop/LawLingo/tests/annotation/test_ner_bio_converter.py) passed all tests in 0.027s.

---

## 7. Validation & Verification Audit

The export validation script [`scripts/validate_ner_annotation_exports.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/validate_ner_annotation_exports.py) executed 8 automated checks:
- **File Presence**: All 10 exported files exist with non-zero byte size.
- **Row Counts**: Exact match across all split partitions (Pool: 9,952; Train: 6,960; Val: 1,488; Test: 1,504; Gold Test: 500).
- **Exact Slicing Match**: 5,721 / 5,721 (100.0%) suggested spans match `text[start:end]` character-for-character.
- **Zero Document Leakage**: Train (1,740 docs), Val (372 docs), and Test (376 docs) are strictly mutually exclusive ($\text{overlap} = 0$). All 500 gold test sentences belong to the test partition (spanning 307 test documents).
- **Tokenizer BIO Integration**: Tested and verified round-trip reconstruction on 20 sample test cases.
- **Original Dataset Integrity**: `data/training/ner_annotations.parquet`, `data/training/document_splits.parquet`, and `data/processed/source_lookup.parquet` are preserved 100% untouched.
