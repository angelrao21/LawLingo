# LawLingo: Model Training Datasets & Annotation Schemas (Storage Location A)

This directory (`data/training/`) stores compact, task-specific datasets formatted strictly for NLP model training and evaluation.

---

## 1. Document-Level Data Splits (`document_splits.parquet`)
- **Partition Ratio**: 70% Train, 15% Validation, 15% Test.
- **Stratification**: Partitioned at the **judgment level** stratified by calendar year (`seed=42`).
- **No Data Leakage**: All sentences, paragraphs, or chunks from a given case reside strictly within one split partition.

---

## 2. Legal Named Entity Recognition (`ner_annotations.parquet`)
- **Schema**:
  - `example_id`: Unique example identifier (`ner_{document_key}_s{index}`).
  - `document_key`: Foreign key mapping to `source_lookup.parquet`.
  - `text`: Sentence text.
  - `entity_spans`: JSON list of span annotations `[{"start": int, "end": int, "label": str, "text": str}]`.
  - `entity_count`: Number of extracted entities.
  - `annotation_status`: `PROVISIONAL_HEURISTIC_UNVERIFIED` or `UNLABELLED_READY_FOR_ANNOTATION`.
  - `split`: `train`, `val`, or `test`.
- **Entity Label Schema**:
  - `PERSON`: Named judges, appellants, respondents, advocates.
  - `COURT`: Supreme Court, High Courts, Tribunals, Sessions Courts.
  - `ORGANIZATION`: Government departments, corporate entities, statutory bodies.
  - `STATUTE`: Official Acts, Codes, Orders (e.g. *Code of Criminal Procedure, 1973*).
  - `SECTION`: Statutory provisions (e.g. *Section 302*, *Article 226*).
  - `CASE_CITATION`: Neutral citations or reporter citations (e.g. *[2023] 16 S.C.R. 872*).
  - `DATE`: Pronouncement and event dates.
  - `LOCATION`: Jurisdictions, districts, states.
- **Verification Notice**: Heuristic labels are marked provisional. No supervised training should be performed until annotations are verified by a human expert.

---

## 3. Rhetorical Role Classification (`rhetorical_roles.parquet`)
- **Schema**:
  - `example_id`: Unique example identifier (`rr_{document_key}_p{index}`).
  - `document_key`: Foreign key mapping to `source_lookup.parquet`.
  - `text`: Paragraph text.
  - `label`: `FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`, `OTHER`, `UNKNOWN`.
  - `annotation_status`: `PROVISIONAL_STRUCTURAL_HEADER` (grounded in explicit judgment headnotes) or `UNLABELLED_FOR_REVIEW` (general text marked `UNKNOWN`).
  - `split`: `train`, `val`, or `test`.
- **Annotation Guidelines**:
  - `ISSUES`: The legal questions framed by the court for decision.
  - `FACTS`: Chronological background events leading to the litigation.
  - `ARGUMENTS`: Contentions raised by appellant/petitioner or respondent counsel.
  - `REASONING`: Court's legal analysis, statutory interpretation, and synthesis.
  - `DECISION`: Final ruling, directions, and disposition (allowed/dismissed).

---

## 4. Semantic Similarity (`similarity_pairs.parquet`)
- **Schema**:
  - `pair_id`: Unique identifier (`sim_conn_{index}`).
  - `document_key`: Foreign key mapping to `source_lookup.parquet`.
  - `query_text`: Reference query or first appeal description.
  - `candidate_text`: Candidate appeal description or legal holding.
  - `relevance_label`: Continuous score 0.0 – 3.0.
  - `annotation_status`: `PROVISIONAL_CONNECTED_MATTER` (genuine co-decided appeals) or `SCHEMA_DEFINED_PENDING_ANNOTATION`.
  - `split`: `train`, `val`, or `test`.
- **Integrity Rule**: No fake negative or synthetic pairs have been generated. Unobserved document pairs must not be assumed to be irrelevant.
