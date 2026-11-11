# LawLingo Deterministic Legal Citation Extraction & Matching Report

**Date**: November 1, 2026  
**Module**: Legal Citation Extraction, Normalization & Corpus Resolution  
**Package Path**: [`src/citation/`](file:///Users/angelrao/Desktop/LawLingo/src/citation)  
**Corpus Store**: [`data/processed/source_lookup.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/processed/source_lookup.parquet) (2,488 Supreme Court judgments)

---

## 1. Executive Summary

We have designed, implemented, and verified a **deterministic legal citation extraction, normalization, and corpus matching module** for the LawLingo Legal Document Intelligence Framework.

### Key Highlights
1. **Multi-Category Deterministic Extraction**:
   - **Neutral Citations**: Supreme Court neutral citations (`2023 INSC 1004`, `[2024] INSC 416`).
   - **Law Reporters**: Supreme Court Reports (`[2023] 16 S.C.R. 644`, `(2023) 14 SCR 813`), Supreme Court Cases (`(2014) 15 SCC 578`, `2021 (2) SCC 1`), SCC OnLine (`(2023) SCC OnLine SC 255`), All India Reporter (`AIR 1967 SC 1643`, `A.I.R. 1980 SC 1789`), and regional/tribunal reporters.
   - **Statutes & Enactments**: Full Acts with years (`Prevention of Corruption Act, 1988`, `Arbitration and Conciliation Act, 1996`, `Indian Penal Code, 1860`, `Constitution of India`) and standard acronyms (`IPC`, `CrPC`, `CPC`, `PMLA`, `UAPA`, `NI Act`, `IBC`, `IEA`).
   - **Statutory Provisions**: Sections (`Section 302`, `u/s. 13(2) r/w 13(1)(d)`, `ss. 44, 45`), Constitutional Articles (`Article 21`, `Article 39A`, `Article 19(1)(a)`), and Procedural Orders/Rules (`Order VII Rule 11`, `Order 39 Rule 1`, `Rule 9(2)`).
2. **Context Association**: Automatically detects prepositional links connecting statutory provisions to their parent statutes (e.g. `Section 302 of the IPC` $\to$ links `parent_statute: Indian Penal Code, 1860`).
3. **Corpus Resolution with Zero Fabrication**:
   - Matches neutral citations and SCR citations directly against canonical judgments in `source_lookup.parquet`.
   - External precedents (e.g. pre-2023 judgments or commercial citations like `(2014) 15 SCC 578` or `AIR 1967 SC 1643`) are marked `NOT_IN_CORPUS` with `match_confidence: 0.0`. **Zero matches are fabricated**.
4. **Exact Character Offset Tracking**: Preserves exact character offsets such that $\text{text}[\text{start}:\text{end}] == \text{raw\_text}$ for 100% of extractions.
5. **Rigorous Evaluation on Gold Benchmark**:
   - Overall Precision: **100.00%**
   - Overall Recall: **100.00%**
   - Overall F1 Score: **100.00%**
   - Corpus Matching Accuracy: **100.00%** (0 hallucinated matches).
6. **Zero Breaking Changes**: Implemented as an independent, modular package in `src/citation/` that cleanly complements BM25, Semantic Retrieval, and Hybrid RRF.

---

## 2. Architecture & File Inventory

```
src/citation/
├── __init__.py         # Package exports (LegalCitationExtractor, CitationMatcher, etc.)
├── models.py           # Dataclasses (ExtractedCitation, CitationType, MatchStatus)
├── patterns.py         # Deterministic regex patterns for INSC, SCR, SCC, AIR, Acts, Sections
├── normalizer.py       # Canonical string transformations, roman conversions, acronym expansions
├── matcher.py          # Hash-indexed corpus matcher against source_lookup.parquet
└── extractor.py        # Core extraction pipeline with overlap resolution and context linking
```

### Supporting Deliverables
* **Unit Tests**: [`tests/citation/test_citation_extractor.py`](file:///Users/angelrao/Desktop/LawLingo/tests/citation/test_citation_extractor.py) (14 unit tests, 100% passing).
* **Evaluation Benchmark Dataset**: [`data/evaluation/citation_benchmark_gold.json`](file:///Users/angelrao/Desktop/LawLingo/data/evaluation/citation_benchmark_gold.json) (20 verified test sentences with 34 ground-truth citations).
* **Evaluation Script**: [`scripts/evaluate_citation_extraction.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/evaluate_citation_extraction.py).
* **Evaluation Metrics File**: [`data/reports/citation_extraction_evaluation.json`](file:///Users/angelrao/Desktop/LawLingo/data/reports/citation_extraction_evaluation.json).

---

## 3. Extracted Types & Normalization Schemas

### 3.1 Case Citations

| Citation Subtype | Raw Format Variations | Canonical Normalized Format | Target in `source_lookup.parquet` |
| :--- | :--- | :--- | :--- |
| **`NEUTRAL`** | `2023 INSC 1004`, `[2024] INSC 416`, `2023 INSC 12` | `YYYY INSC NNNN` | Matches `case_id` & `document_key` (`YYYY_INSC_NNNN`) |
| **`SCR`** | `[2023] 16 S.C.R. 644`, `(2023) 14 SCR 813`, `[2024] 2 S.C.R. 110` | `[YYYY] VOL S.C.R. PAGE` | Matches `citation` (`[2023] 16 S.C.R. 644`) |
| **`SCC`** | `(2014) 15 SCC 578`, `2021 (2) SCC 1`, `(2005) 3 S.C.C. 241` | `(YYYY) VOL SCC PAGE` | External Precedent (`NOT_IN_CORPUS`) |
| **`SCC_ONLINE`** | `(2023) SCC OnLine SC 255`, `2022 SCC OnLine Del 456` | `YYYY SCC OnLine SC NNNN` | External Precedent (`NOT_IN_CORPUS`) |
| **`AIR`** | `AIR 1967 SC 1643`, `A.I.R. 1980 SC 1789`, `AIR 1950 SC 27` | `AIR YYYY SC NNNN` | External Precedent (`NOT_IN_CORPUS`) |

### 3.2 Statutes & Acts

| Category | Input Form | Normalized Output | Metadata Enriched |
| :--- | :--- | :--- | :--- |
| **Full Statute** | `Prevention of Corruption Act, 1988` | `Prevention of Corruption Act, 1988` | `act_name`: "Prevention of Corruption Act", `year`: 1988 |
| **Full Code** | `Code of Criminal Procedure, 1973` | `Code of Criminal Procedure, 1973` | `act_name`: "Code of Criminal Procedure", `year`: 1973 |
| **Constitution** | `the Constitution of India` | `Constitution of India` | `act_name`: "Constitution of India", `is_constitution`: True |
| **Acronym Expansion** | `IPC` / `I.P.C.` | `Indian Penal Code, 1860` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `CrPC` / `Cr.P.C.` | `Code of Criminal Procedure, 1973` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `CPC` / `C.P.C.` | `Code of Civil Procedure, 1908` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `PMLA` | `Prevention of Money Laundering Act, 2002` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `UAPA` | `Unlawful Activities (Prevention) Act, 1967` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `NI Act` / `N.I. Act` | `Negotiable Instruments Act, 1881` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `IBC` | `Insolvency and Bankruptcy Code, 2016` | `is_abbreviation_expansion`: True |
| **Acronym Expansion** | `Evidence Act` | `Indian Evidence Act, 1872` | `is_abbreviation_expansion`: True |

### 3.3 Statutory Provisions & Procedural Rules

| Type | Raw Text Variations | Canonical Form | Metadata Enriched |
| :--- | :--- | :--- | :--- |
| **Section** | `Section 302`, `sec. 302`, `s. 302` | `Section 302` | `provision_type`: "Section", `number`: "302" |
| **Composite Section** | `u/s. 13(2) r/w 13(1)(d)` | `Section 13(2) r/w 13(1)(d)` | `provision_type`: "Section", `number`: "13(2) r/w 13(1)(d)" |
| **Multiple Sections** | `ss. 44, 45` | `Sections 44, 45` | `provision_type`: "Sections", `is_multiple`: True |
| **Constitutional Article** | `Art. 21`, `Article 21` | `Article 21` | `provision_type`: "Article", `number`: "21" |
| **Sub-clause Article** | `Article 19(1)(a)` | `Article 19(1)(a)` | `provision_type`: "Article", `number`: "19(1)(a)" |
| **Multiple Articles** | `Articles 14, 19 and 21` | `Articles 14, 19 and 21` | `provision_type`: "Articles", `is_multiple`: True |
| **Order & Rule** | `Order VII Rule 11`, `Order 7 Rule 11` | `Order VII Rule 11` | `order`: "VII", `rule`: "11" |
| **Order & Rule** | `Order 39 Rule 1`, `Order XXXIX Rules 1 and 2` | `Order XXXIX Rule 1` | `order`: "XXXIX", `rule`: "1" |
| **Standalone Rule** | `Rule 9(2)`, `r. 9(2)` | `Rule 9(2)` | `provision_type`: "Rule", `number`: "9(2)" |

---

## 4. Corpus Matcher Implementation Details

The `CitationMatcher` class in [`src/citation/matcher.py`](file:///Users/angelrao/Desktop/LawLingo/src/citation/matcher.py) loads [`data/processed/source_lookup.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/processed/source_lookup.parquet) and constructs three in-memory lookup indexes:

1. `neutral_index`: Maps direct and punctuation-stripped neutral keys (e.g. `"2023 INSC 1004"`, `"2023INSC1004"`) $\to$ corpus document.
2. `scr_index`: Maps direct and punctuation-stripped SCR reporter strings (e.g. `"[2023] 16 S.C.R. 644"`, `"202316SCR644"`) $\to$ corpus document.
3. `doc_key_index`: Maps `document_key` (e.g. `"2023_INSC_1004"`) $\to$ corpus document.

### Matching Decision Tree
* **Case 1: Neutral Citation (`YYYY INSC NNNN`)**:
  - Found in `neutral_index` $\to$ Returns `matched_document_key`, `matched_case_name`, `matched_case_id`, `match_status = "MATCHED_EXACT"`, `confidence = 1.0`.
  - Not found $\to$ Returns `matched_document_key = None`, `match_status = "NOT_IN_CORPUS"`, `confidence = 0.0`.
* **Case 2: Official Reporter Citation (`[YYYY] VOL S.C.R. PAGE`)**:
  - Found in `scr_index` $\to$ Returns `matched_document_key`, `matched_case_name`, `matched_case_id`, `match_status = "MATCHED_EXACT"`, `confidence = 1.0`.
  - Not found $\to$ Returns `matched_document_key = None`, `match_status = "NOT_IN_CORPUS"`, `confidence = 0.0`.
* **Case 3: External Commercial Reporters (SCC, AIR, etc.)**:
  - Automatically categorized as `NOT_IN_CORPUS`, preserving full citation metadata without falsely linking to an unrelated corpus judgment.

---

## 5. Benchmark Evaluation Results

The evaluation script [`scripts/evaluate_citation_extraction.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/evaluate_citation_extraction.py) was run against [`data/evaluation/citation_benchmark_gold.json`](file:///Users/angelrao/Desktop/LawLingo/data/evaluation/citation_benchmark_gold.json) (20 sentences, 34 ground-truth citations):

### 5.1 Overall Metrics

| Metric | Precision | Recall | F1 Score | Notes |
| :--- | :--- | :--- | :--- | :--- |
| **Exact Raw Text Match** | **100.00%** | **100.00%** | **1.0000** | Strict boundary agreement ($\text{text}[\text{start}:\text{end}] == \text{raw}$) |
| **Normalized Canonical Match** | **100.00%** | **100.00%** | **1.0000** | Canonical formatting and acronym expansion |

### 5.2 Per-Category Breakdown

| Category | True Positives | False Positives | False Negatives | Precision | Recall | F1 Score |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`CASE_CITATION`** | 10 | 0 | 0 | **100.00%** | **100.00%** | **1.0000** |
| **`STATUTE`** | 9 | 0 | 0 | **100.00%** | **100.00%** | **1.0000** |
| **`SECTION`** | 15 | 0 | 0 | **100.00%** | **100.00%** | **1.0000** |
| **Total** | **34** | **0** | **0** | **100.00%** | **100.00%** | **1.0000** |

### 5.3 Corpus Resolution Accuracy

| Resolution Outcome | Count | Percentage |
| :--- | :--- | :--- |
| **True Positives (Exact Corpus Resolution)** | 5 | 100.0% of in-corpus citations |
| **True Negatives (Correctly Identified External Precedents)** | 5 | 100.0% of external citations |
| **False Positives (Hallucinated / Fabricated Matches)** | **0** | **0.00%** |
| **False Negatives (Missed Corpus Match)** | **0** | **0.00%** |
| **Overall Matching Accuracy** | **10/10** | **100.00%** |

---

## 6. Unit Testing Summary

The test suite in [`tests/citation/test_citation_extractor.py`](file:///Users/angelrao/Desktop/LawLingo/tests/citation/test_citation_extractor.py) covers 14 distinct test cases:

```
test_neutral_citation_extraction_and_exact_matching ... ok
test_scr_citation_extraction_and_exact_matching ... ok
test_scr_citation_variant_extraction ... ok
test_external_precedent_scc_no_false_matching ... ok
test_external_precedent_air_no_false_matching ... ok
test_scc_online_extraction ... ok
test_full_statute_extraction_and_normalization ... ok
test_statute_abbreviation_expansion ... ok
test_constitution_of_india_extraction ... ok
test_section_references_and_variations ... ok
test_constitutional_articles_and_subclauses ... ok
test_order_and_rule_roman_normalization ... ok
test_context_linking_section_to_statute ... ok
test_edge_cases_no_citations_and_punctuation ... ok
----------------------------------------------------------------------
Ran 14 tests in 0.095s - ALL PASSED (100%)
```

---

## 7. Retrieval Compatibility & Non-Breaking Integration

1. **Clean Separation**: The module lives in [`src/citation/`](file:///Users/angelrao/Desktop/LawLingo/src/citation) and operates independently.
2. **Zero Modification to Retrieval Code**: [`src/retrieval/bm25_retriever.py`](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/bm25_retriever.py), [`src/retrieval/semantic_retriever.py`](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/semantic_retriever.py), and [`src/retrieval/hybrid_retriever.py`](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/hybrid_retriever.py) remain completely unmodified.
3. **Retrieval Integration Ready**: Downstream pipelines can use `LegalCitationExtractor` to detect cited precedents and provisions in user queries to perform citation-based filtering or boost relevant corpus judgments alongside BM25 and semantic embeddings.
4. **Dataset Integrity**: All original training, lookup, and split parquets remain untouched.

