# LawLingo: BM25 Legal Retrieval Baseline Report

**Project**: LawLingo — Legal Document Intelligence Framework  
**Date**: October 26, 2026  
**Corpus**: Indian Supreme Court Judgments (2023–2025)  
**Implementation Modules**:
- Retriever Engine: [`src/retrieval/bm25_retriever.py`](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/bm25_retriever.py)
- Index Builder CLI: [`scripts/build_bm25_index.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/build_bm25_index.py)
- Search Engine CLI: [`scripts/search_bm25.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/search_bm25.py)
- Evaluation Workflow: [`scripts/evaluate_bm25.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/evaluate_bm25.py)
- Test Suite: [`tests/retrieval/test_bm25.py`](file:///Users/angelrao/Desktop/LawLingo/tests/retrieval/test_bm25.py)

---

## 1. Executive Implementation Summary

A complete, high-performance, classical legal Information Retrieval (IR) baseline was implemented for the LawLingo framework. The retrieval engine is strictly non-generative, requiring zero LLMs, external APIs, or internet access. It operates directly over 70,711 fine-grained legal chunks extracted from 2,488 Supreme Court of India judgments, resolving every retrieved passage back to official citations, case titles, dates, coram, and original source PDFs/texts in $O(1)$ time.

---

## 2. Input Datasets & Schemas

The retrieval engine ingests pre-audited tabular datasets in Storage Location B (`data/processed/`):

### A. Legal Chunks (`data/processed/legal_chunks.parquet`)
- **Row Count**: 70,711 chunks
- **Columns**:
  - `chunk_id` (str): Unique stable ID (e.g. `2023_INSC_1008_c0001`)
  - `document_key` (str): Foreign key to canonical judgment
  - `chunk_text` (str): Paragraph/sentence-bounded legal text
  - `chunk_index` (int): 0-indexed position in document
  - `start_char` (int): Character start offset in source text
  - `end_char` (int): Character end offset in source text
  - `page_start` (int): Source judgment page start
  - `page_end` (int): Source judgment page end

### B. Canonical Source Lookup (`data/processed/source_lookup.parquet`)
- **Row Count**: 2,488 canonical records (1:1 with physical judgments)
- **Columns**: `document_key`, `case_id`, `case_name`, `citation`, `petitioner`, `respondent`, `judgment_year`, `decision_date`, `judge`, `disposal_nature`, `court`, `source_pdf_path`, `source_text_path`, `connected_records_count`.

---

## 3. Tokenization & BM25 Configuration

### A. Deterministic Legal Tokenizer (`legal_tokenize`)
Standard general-purpose NLP tokenizers destroy legal citations and statutory sections (e.g., stripping periods, separating numbers, or mutilating legal terms). LawLingo implements a specialized deterministic tokenizer:

1. **Section & Article Linking**:
   - `Section 498A` / `s. 498A` / `u/s 498A` $\to$ `['section_498a', 'section', '498a']`
   - `Article 21` / `Art. 21` $\to$ `['article_21', 'article', '21']`
   - `Order VII Rule 11` $\to$ `['order_vii', 'order', 'vii', 'rule_11', 'rule', '11']`
2. **Neutral & Reporter Citations**:
   - `2023 INSC 30` $\to$ `['2023_insc_30', '2023', 'insc', '30']`
3. **Statutory Abbreviations**:
   - Preserves `IPC`, `CrPC`, `CPC`, `NDPS`, `PMLA`, `UAPA`, `POCSO`, `S.C.R.`
4. **Hyphenated Legal Concepts**:
   - Preserves `inter-se`, `bona-fide`, `prima-facie`, `suo-motu`, `sub-section`
5. **IDF Floor**:
   - Non-negative IDF floor (`idf >= 0.0001`) prevents negative weights on high-frequency terms.

### B. BM25 Parameters
- **Algorithm**: Okapi BM25 (`BM25Okapi`)
- **$k_1$ (Term Saturation)**: `1.5`
- **$b$ (Document Length Normalization)**: `0.75`

---

## 4. Index Artifacts & Build Performance

The index was built and serialized under `data/indexes/bm25/`:

| Artifact | File Path | File Size | Description |
| :--- | :--- | :--- | :--- |
| **Model** | `data/indexes/bm25/bm25_model.pkl` | **104.5 MB** | Serialized BM25Okapi term frequency matrices and IDF dictionaries. |
| **Catalog** | `data/indexes/bm25/chunk_catalog.parquet` | **61.5 MB** | 1:1 chunk metadata catalog with character offsets and page references. |
| **Manifest** | `data/indexes/bm25/index_manifest.json` | **0.4 KB** | Configuration, corpus size, build timestamps, and parameter manifest. |
| **Total** | `data/indexes/bm25/` | **166.01 MB** | Complete deployable retrieval index. |

- **Total Chunks Indexed**: **70,711** (100% indexed, 0 rejected/skipped)
- **Unique Judgments Indexed**: **2,488**
- **Index Build Duration**: **14.15 seconds**
- **Single-Query Search Latency**: **~15 to 25 milliseconds**

---

## 5. Search Smoke-Test Outcomes (Actual Retrieved Data)

All five required smoke-test queries were executed against the full 70,711-chunk index:

### Smoke Query 1: `"anticipatory bail and personal liberty"`
- **Top 1 Result**:
  - **Rank 1 (Score: 32.7991)**: `2025_INSC_1114_c0002` (Page 2)
  - **Case**: *Anna Waman Bhalerao v. State of Maharashtra* (`[2025] 9 S.C.R. 982`)
  - **Excerpt**: *"Constitution of India – Arts.14, 21 – Prolonged delay in disposal of bail/anticipatory bail applications, denial of justice – Anticipatory bail applications filed by the appellants before High Court in 2019 remained pending and were finally rejected by the impugned judgment in 2025: Held: Inordinate delay in the disposal of the..."*
- **Top 2 Result**:
  - **Rank 2 (Score: 32.7873)**: `2023_INSC_1008_c0062` (Page 54)
  - **Case**: *Priya Indoria v. State of Karnataka and Ors.* (`[2023] 15 S.C.R. 525`)
  - **Excerpt**: *"favorable to personal liberty subject to fair and effective administration of criminal justice... A remedy such as anticipatory bail secures citizens afflicted in difficult life circumstances... We deem it fit to distinguish between..."*

---

### Smoke Query 2: `"Article 21 right to life and personal liberty"` (Document Mode)
- **Top 1 Result**:
  - **Rank 1 (Score: 48.9552)**: `2023_INSC_4` (*Kaushal Kishor v. State of Uttar Pradesh & Ors.* — `[2023] 8 S.C.R. 581`)
  - **Coram**: S. Abdul Nazeer, B.R. Gavai, A.S. Bopanna, V. Ramasubramanian, B.V. Nagarathna, JJ. (Constitution Bench)
  - **Matching Chunks**: 255 matching chunks in judgment
  - **Evidence Passage** (Pages 6-6): Landmark synthesis on the expansion of Article 19 & 21 fundamental rights against non-state instrumentalities.
- **Top 2 Result**:
  - **Rank 2 (Score: 45.7650)**: `2025_INSC_1304` (*R. Rajendran v. Kamar Nisha* — `[2025] 12 S.C.R. 123`)
  - **Evidence Passage** (Pages 20-20): Analysis of fundamental right to privacy under Article 21 concerning involuntary DNA testing.

---

### Smoke Query 3: `"Section 498A cruelty and matrimonial disputes"`
- **Top 1 Result**:
  - **Rank 1 (Score: 47.3583)**: `2024_INSC_953_c0018` (Page 13)
  - **Case**: *Dara Lakshmi Narayana & Others v. State of Telangana & Another* (`[2024] 12 S.C.R. 559`)
  - **Excerpt**: *"The inclusion of Section 498A of the IPC by way of an amendment was intended to curb cruelty inflicted on a woman by her husband and his family, ensuring swift justice..."*
- **Top 2 Result**:
  - **Rank 2 (Score: 45.5389)**: `2024_INSC_1014_c0038` (Page 37)
  - **Case**: *Rinku Baheti v. Sandesh Sharda* (`[2024] 12 S.C.R. 1355`)

---

### Smoke Query 4: `"quashing of criminal proceedings"`
- **Top 1 Result**:
  - **Rank 1 (Score: 20.2397)**: `2025_INSC_840_c0000` (Page 1)
  - **Case**: *State by Deputy Superintendent of Police v. B.T. Ramesh & Anr.* (`[2025] 8 S.C.R. 202`)
  - **Headnote Issue**: *"Issue arose whether the High Court was justified in quashing the criminal proceedings, on the grounds of the chargesheet having been filed more than four years after..."*
- **Top 2 Result**:
  - **Rank 2 (Score: 20.1865)**: `2025_INSC_1153_c0000` (Page 1)
  - **Case**: *Anukul Singh v. State of Uttar Pradesh and Anr.* (`[2025] 9 S.C.R. 1401`)

---

### Smoke Query 5: `"principles governing regular bail"`
- **Top 1 Result**:
  - **Rank 1 (Score: 25.1863)**: `2025_INSC_320_c0015` (Page 16)
  - **Case**: *Devinder Kumar Bansal v. The State of Punjab* (`[2025] 3 S.C.R. 1531`)
- **Top 2 Result**:
  - **Rank 2 (Score: 20.0182)**: `2025_INSC_768_c0034` (Page 34)
  - **Case**: *Kasireddy Upender Reddy v. State of Andhra Pradesh* (`[2025] 7 S.C.R. 105`)
  - **Excerpt**: *"with law keeping in mind the well-settled principles governing the grant of regular bail..."*

---

## 6. Test Suite Execution Summary

The test suite [`tests/retrieval/test_bm25.py`](file:///Users/angelrao/Desktop/LawLingo/tests/retrieval/test_bm25.py) covers all 15 required unit tests:

```text
Ran 15 tests in 0.086s
Status: OK (15 passed, 0 failed, 0 errors)
```

1. `test_01_index_construction`: Verified construction on synthetic corpus.
2. `test_02_index_serialization_and_reload`: Verified persistence, reloading, and score equivalence.
3. `test_03_deterministic_tokenization`: Verified determinism of legal tokenizer.
4. `test_04_citation_and_section_preservation`: Verified preservation of Section 498A, Article 21, and citations.
5. `test_05_query_normalization_consistency`: Verified case-insensitivity and whitespace normalization.
6. `test_06_descending_score_ordering`: Verified results are sorted by score descending.
7. `test_07_deterministic_tie_handling`: Verified secondary sort by `chunk_id` on tied scores.
8. `test_08_empty_and_invalid_queries`: Verified graceful handling of empty, whitespace, and unseen queries.
9. `test_09_invalid_top_k`: Verified rejection of $k \le 0$ with `ValueError`.
10. `test_10_missing_optional_metadata`: Verified graceful handling when metadata is unavailable.
11. `test_11_chunk_to_document_metadata_mapping`: Verified metadata enrichment from canonical lookup.
12. `test_12_document_level_aggregation`: Verified deduplication and evidence chunk selection in document mode.
13. `test_13_duplicate_chunk_detection`: Verified ValueError on duplicate chunk IDs.
14. `test_14_index_manifest_validation`: Verified presence and schema of `index_manifest.json`.
15. `test_15_reproducibility`: Verified identical results across independent index builds.

---

## 7. Status of Retrieval Evaluation & Metrics

- **Evaluation Script**: [`scripts/evaluate_bm25.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/evaluate_bm25.py)
- **Relevance Query Template**: [`data/evaluation/queries_template.csv`](file:///Users/angelrao/Desktop/LawLingo/data/evaluation/queries_template.csv)

> [!IMPORTANT]
> **Academic Integrity Statement**: The query template currently contains sample candidate queries without human legal ground truth. Per project instructions, **no synthetic or fake relevance metrics (MRR, nDCG, Recall, Precision) have been fabricated**.
> When legal experts annotate the pairs in `queries_template.csv` using the 0–3 relevance scale, executing `python3 scripts/evaluate_bm25.py` will automatically compute formal Recall@5, Recall@10, MRR@10, nDCG@10, and Precision@10.

---

## 8. CLI Usage Guide

```bash
# 1. Build the index (from chunks and lookup tables)
python3 scripts/build_bm25_index.py

# 2. Run passage-level retrieval (terminal output)
python3 scripts/search_bm25.py --query "anticipatory bail and personal liberty" --top-k 10

# 3. Run case-level aggregated retrieval (document mode)
python3 scripts/search_bm25.py --query "Article 21 right to life" --top-k 5 --mode document

# 4. Export search results to JSON
python3 scripts/search_bm25.py --query "Section 498A cruelty" --top-k 5 --format json --output-file results.json

# 5. Run test suite
python3 -m unittest tests/retrieval/test_bm25.py -v

# 6. Run evaluation workflow
python3 scripts/evaluate_bm25.py
```
