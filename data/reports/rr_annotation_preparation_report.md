# LawLingo Rhetorical Role Classification Human Review Annotation Preparation Report

**Date**: November 1, 2026  
**Module**: Rhetorical Role Classification (Sequence Classification)  
**Target Candidate**: `law-ai/InLegalBERT` & Transformer Baselines  
**Output Directory**: [`data/annotation/rhetorical_roles/`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles)

---

## 1. Executive Summary & Core Decisions

To prepare LawLingo for training rhetorical role sequence classification models across Indian Supreme Court judgments (2023–2025), we have established a human review workflow and benchmark package.

### Key Highlights
1. **Canonical 7 Rhetorical Role Classes**:
   $$\{\text{FACTS}, \text{ISSUES}, \text{ARGUMENTS}, \text{EVIDENCE}, \text{REASONING}, \text{DECISION}, \text{PROCEDURAL}\}$$
2. **Explicit Single-Label Paradigm Decision (No Silent Mixing)**:
   * **Primary Target Variable (`verified_primary_label`)**: Every paragraph receives **exactly one mutually exclusive primary rhetorical role**. This aligns with `law-ai/InLegalBERT` multi-class sequence classification using CrossEntropyLoss over the 7 classes.
   * **Auxiliary Context (`secondary_labels`)**: Annotators may record secondary roles (JSON list) for multi-functional transition paragraphs. This field is **strictly informational metadata** for human qualitative error analysis and is **never mixed into the single-label training target**.
3. **Quarantine of `UNKNOWN`**: The original `UNKNOWN` provenance status represents unreviewed text. It is **never treated as a genuine training class or suggestion**. `suggested_label` is empty (`""`) for all unlabelled paragraphs.
4. **Provisional Suggestions as Non-Binding Hints**: The 34 heuristic labels (`DECISION`: 33, `FACTS`: 1) matching judgment prefixes (`Held:`) are presented strictly as non-binding suggestions (`suggested_label`), while `verified_primary_label` remains strictly unassigned (`""`) pending human review.
5. **Stratified Sampling Across Years and Positions**: The 600-paragraph gold-standard test set is stratified across all calendar years (200 each from 2023, 2024, 2025) and all 5 paragraph positions ($p_0$ through $p_4$, exactly 120 per position; 40 per cell), eliminating structural position bias and class imbalance.
6. **Zero Document Leakage**: Judgment-level splits from [`data/training/document_splits.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/training/document_splits.parquet) (Train 1,740 / Val 372 / Test 376 docs) are strictly preserved with **0 document overlap**.

---

## 2. Inventory of Exported Files

All assets are exported under [`data/annotation/rhetorical_roles/`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles):

| File | Format | Records | Size | Description |
| :--- | :--- | :--- | :--- | :--- |
| [`rhetorical_roles_annotation_pool.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rhetorical_roles_annotation_pool.parquet) | Parquet | **12,363** | 9.63 MB | Complete human-review pool preserving all original provenance and review tracking fields. |
| [`rr_train_tasks.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_train_tasks.parquet) | Parquet | **8,655** | 6.74 MB | Train split review partition (1,740 judgments). |
| [`rr_val_tasks.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_val_tasks.parquet) | Parquet | **1,838** | 1.44 MB | Validation split review partition (372 judgments). |
| [`rr_test_tasks.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_test_tasks.parquet) | Parquet | **1,870** | 1.47 MB | Test split review partition (376 judgments). |
| [`rr_gold_test_double_annotation.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet) | Parquet | **600** | 536.0 KB | Stratified gold-standard test set with dual-annotator and adjudication fields. |
| [`rr_gold_test_double_annotation.jsonl`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_gold_test_double_annotation.jsonl) | JSONL | **600** | 1.51 MB | Standard JSON Lines export ready for direct import into Label Studio, Doccano, or Prodigy. |
| [`rr_gold_test_double_annotation_manifest.json`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_gold_test_double_annotation_manifest.json) | JSON | — | 1.1 KB | Dataset metadata, stratification matrix, and agreement benchmarks. |
| [`rr_annotation_sample_preview.json`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_annotation_sample_preview.json) | JSON | 7 | 15.5 KB | Human inspection preview covering suggested vs. raw items across paragraph positions. |
| [`ANNOTATION_GUIDELINES.md`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/ANNOTATION_GUIDELINES.md) | Markdown | — | 15.3 KB | Comprehensive guidelines covering positive/negative examples, definitions, and boundary rules for all 7 classes. |
| [`ANNOTATION_SCHEMA.json`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/ANNOTATION_SCHEMA.json) | JSON Schema | — | 3.2 KB | Formal Draft-07 JSON Schema enforcing review records and status enums. |

---

## 3. Review Task Schema & Fields

Each task in the review pool contains:

```
├── Preserved Provenance Fields
│   ├── example_id              (e.g., "rr_2023_INSC_1004_p0000")
│   ├── document_key            (Foreign key to source_lookup.parquet)
│   ├── text                    (Full paragraph text, mean ~247 words)
│   ├── existing_label          (Original label: UNKNOWN, DECISION, or FACTS)
│   ├── annotation_status       (PROVISIONAL_STRUCTURAL_HEADER or UNLABELLED_FOR_REVIEW)
│   ├── split                   (train, val, or test)
│   ├── judgment_year           (2023, 2024, or 2025)
│   └── paragraph_position      (0 to 4 within the judgment)
│
├── Non-Binding Suggestions (Hints for Annotators)
│   ├── suggested_label         ("DECISION", "FACTS", or "" - NEVER "UNKNOWN")
│   └── is_heuristic_suggestion (Boolean: True if provisional header detected, False if unlabelled)
│
└── Human Verification Fields (Strictly Unverified Initially)
    ├── verified_primary_label  (Mutually exclusive target: FACTS, ISSUES, ARGUMENTS,
    │                            EVIDENCE, REASONING, DECISION, PROCEDURAL; initially "")
    ├── secondary_labels        (JSON list string: e.g. ["ARGUMENTS"]; initially "[]")
    ├── annotator_id            (String: e.g. "lawyer_01")
    ├── review_status           (Enums: PENDING_REVIEW, IN_REVIEW, ACCEPTED_SUGGESTION,
    │                            ASSIGNED_LABEL, CORRECTED_LABEL, FLAGGED_FOR_ADJUDICATION)
    ├── annotation_notes        (Free text for ratio nuances, boundary ambiguity)
    └── review_timestamp        (ISO 8601 completion timestamp)
```

---

## 4. Canonical Rhetorical Roles Taxonomy Summary

The detailed guidelines in [`data/annotation/rhetorical_roles/ANNOTATION_GUIDELINES.md`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/ANNOTATION_GUIDELINES.md) define each class:

| Class | Definition & Communicative Function | Disambiguation Rule | Supreme Court Positive Example |
| :--- | :--- | :--- | :--- |
| **`FACTS`** | Historical narrative of events, disputes, transactions, and lower court trial history. | Recounts factual origins. Does not critique witness credibility (use `EVIDENCE`) or administrative coram (use `PROCEDURAL`). | *"Suit filed by the appellant claiming title over properties of late 'V' under a registered Will. Case was that he was adopted on 18.04.1982 at Sri Sri Raghunadha Swamy Temple..."* |
| **`ISSUES`** | Specific questions of law, statutory interpretation, or constitutional conflicts framed by the court. | Frames objective question for adjudication. Counsel submissions are `ARGUMENTS`. | *"Issue for consideration: High Court whether justified in dismissing the bail application seeking bail in Complaint Case under Section 45 PMLA..."* |
| **`ARGUMENTS`** | Contentions, submissions, and legal propositions advanced by appellant or respondent counsel. | Counsel speaking. The Court's assessment of these arguments is `REASONING`. | *"Learned Senior Counsel for the appellant vehemently argued that the attesting witness having been examined, Section 68 Evidence Act stood satisfied..."* |
| **`EVIDENCE`** | Critical appraisal, forensic evaluation, credibility critique of witness depositions and exhibits. | Evaluates proof and witness testimony. Simple factual narrative without critique is `FACTS`. | *"PW-2 failed to produce admitted signatures before the Trial Court. The deposition is riddled with material contradictions regarding execution..."* |
| **`REASONING`** | Substantive legal rationale, doctrine synthesis, precedent reconciliation, and ratio decidendi. | The Court's analytical voice. Explains *why* the court decides. Operative decree is `DECISION`. | *"Offence punishable u/s 120B IPC becomes scheduled offence only if conspiracy is to commit an offence included in Schedule. Penal statutes must be strictly construed..."* |
| **`DECISION`** | Operative ruling, disposal order, directions, sentencing order, or relief granted/denied. | States *what* the court orders (*"Appeal is allowed / dismissed; conviction set aside"*). Doctrinal explanation is `REASONING`. | *"In the result, the appeal succeeds and is allowed. The judgment of the High Court is hereby set aside, and decree of the Trial Court is restored with costs throughout."* |
| **`PROCEDURAL`** | Administrative metadata, bench coram, appearances of counsel, leave granted, condonation of delay. | Administrative listings. Factual narrative of lower court trial history is `FACTS`. | *"CASE DETAILS: Civil Appeal No. 2435 of 2010. [C.T. RAVIKUMAR AND SANJAY KUMAR, JJ.] Appearances: Basant R., Sr. Adv., Mukesh Kumar, Adv. Leave granted..."* |

---

## 5. Gold-Standard Test Set & Double-Annotation Setup

A **600-paragraph gold-standard test set** was sampled from the `test` split ([`rr_gold_test_double_annotation.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet) and [`rr_gold_test_double_annotation.jsonl`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_gold_test_double_annotation.jsonl)):

### 5.1 Stratification Matrix (Eliminating Class & Position Imbalance)
Judgments naturally place procedural/factual text early and reasoning/decisions late. To avoid skewing annotations, sampling is stratified across all 15 $(Year \times Position)$ bins:

| Paragraph Position ($p_0$ – $p_4$) | Year 2023 | Year 2024 | Year 2025 | Total per Position | Expected Predominant Roles |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **$p_0$** (Beginning / Headers) | 40 | 40 | 40 | **120** | `PROCEDURAL`, `FACTS`, `ISSUES` |
| **$p_1$** (Background / Citations) | 40 | 40 | 40 | **120** | `FACTS`, `EVIDENCE`, `PROCEDURAL` |
| **$p_2$** (Trial History / Evidence) | 40 | 40 | 40 | **120** | `FACTS`, `ARGUMENTS`, `EVIDENCE` |
| **$p_3$** (Arguments / Legal Analysis) | 40 | 40 | 40 | **120** | `ARGUMENTS`, `REASONING` |
| **$p_4$** (Ratio / Final Disposition) | 40 | 40 | 40 | **120** | `REASONING`, `DECISION` |
| **Total per Year** | **200** | **200** | **200** | **600** | Balanced multi-class pool |

### 5.2 Double-Annotation & Disagreement Tracking Protocol
* Double-blind review by `annotator_1` and `annotator_2`.
* Tracking fields:
  * `annotator_1_primary_label`, `annotator_1_secondary_labels`, `annotator_1_status`, `annotator_1_notes`
  * `annotator_2_primary_label`, `annotator_2_secondary_labels`, `annotator_2_status`, `annotator_2_notes`
  * `adjudicated_primary_label`, `adjudicated_secondary_labels`, `adjudicator_id`, `adjudication_status`, `adjudication_notes`
  * `is_disagreement` (boolean flag) and `disagreement_type` (`LABEL_DISCORDANCE`, `AGREED`)
  * `iaa_cohen_kappa`: Target $\ge 0.80$

---

## 6. Validation Audit

The validation script [`scripts/validate_rr_annotation_exports.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/validate_rr_annotation_exports.py) executed 8 automated checks:

```
[CHECK 1] Verifying file presence and non-zero size...      ✓ 10/10 files present and valid
[CHECK 2] Verifying record counts across partitions...      ✓ Pool: 12,363 | Train: 8,655 | Val: 1,838 | Test: 1,870 | Gold: 600
[CHECK 3] Verifying schema and required review fields...    ✓ All fields present; unverified state strictly maintained
[CHECK 4] Strict UNKNOWN isolation...                       ✓ UNKNOWN quarantined: 0 instances in suggested_label or verified targets
[CHECK 5] Verifying balanced sampling in gold test set...   ✓ 200 per year (2023, 2024, 2025); exact 40-per-cell stratification
[CHECK 6] Checking document split coverage and leakage...  ✓ Train (1740 docs), Val (372 docs), Test (376 docs) strictly disjoint (0 overlap)
[CHECK 7] Verifying gold standard double-annotation...      ✓ Disagreement tracking and dual slots present across all 600 records
[CHECK 8] Confirming original input datasets preserved...   ✓ All original parquets intact and untouched
```

