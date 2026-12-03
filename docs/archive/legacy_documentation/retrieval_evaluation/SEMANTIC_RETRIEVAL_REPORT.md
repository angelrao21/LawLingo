# LawLingo: Non-Generative Semantic Retrieval Baseline Report

**Project**: LawLingo — Legal Document Intelligence Framework  
**Phase**: Phase 2 — Semantic Retrieval Implementation & Evaluation  
**Date**: October 26, 2026  
**Corpus**: Indian Supreme Court Judgments (2023–2025)  
**Implementation Modules**:
- Retriever Engine: [`src/retrieval/semantic_retriever.py`](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/semantic_retriever.py)
- Index Builder CLI: [`scripts/build_semantic_index.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/build_semantic_index.py)
- Search Engine CLI: [`scripts/search_semantic.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/search_semantic.py)
- Comparison Workflow: [`scripts/compare_retrieval.py`](file:///Users/angelrao/Desktop/LawLingo/scripts/compare_retrieval.py)
- Test Suite: [`tests/retrieval/test_semantic.py`](file:///Users/angelrao/Desktop/LawLingo/tests/retrieval/test_semantic.py)
- Serialized Artifacts: [`data/indexes/semantic/`](file:///Users/angelrao/Desktop/LawLingo/data/indexes/semantic/)

---

## 1. Executive Summary

In compliance with strict project guidelines and academic integrity standards, a complete **non-generative dense semantic retrieval baseline** was implemented and deployed for the LawLingo framework. 

Key attributes of this implementation:
1. **Zero Generative LLMs / External APIs**: Uses a purely non-generative sentence transformer bi-encoder (`sentence-transformers/all-MiniLM-L6-v2`) strictly for vector embedding generation. No generative language models (GPT, Claude, Gemini) or external API calls are used.
2. **Complete Corpus Coverage**: All **70,711 legal chunks** across **2,488 canonical Supreme Court judgments** were embedded into 384-dimensional normalized vectors with zero missing or skipped chunks.
3. **Hardware Acceleration**: Utilized Apple Silicon Metal Performance Shaders (`mps`) device acceleration with batch inference (`batch_size=256`), completing full-corpus embedding in **386.64 seconds (~6.4 minutes)**.
4. **Instant O(1) Source Traceability**: Every retrieved passage is linked back to its exact `chunk_id`, character offsets, source page numbers, judgment citation, case title, disposal nature, bench, and original text/PDF files.
5. **Rigorous Validation**: All 12 unit and integration tests passed cleanly in `tests/retrieval/test_semantic.py`.

---

## 2. Model Selection Rationale & Domain Analysis

### A. Selected Model: `sentence-transformers/all-MiniLM-L6-v2`
- **Architecture**: 6-layer MiniLM transformer bi-encoder (Wang et al., 2020)
- **Parameters**: ~22.7 million parameters
- **Embedding Dimension**: 384 dimensions
- **License**: Apache License 2.0 (permissive, open-source)
- **Primary Pretraining Corpus**: 1B+ sentence pairs covering diverse semantic textual similarity tasks.

### B. Suitability for Initial Legal Baseline
1. **Practical Footprint**: Requiring only ~90 MB for model weights and generating 108.6 MB of embeddings for 70,711 chunks, the model easily runs in memory on student development laptops without GPU server clusters.
2. **Cosine Similarity Optimization**: The model is trained with cosine similarity loss; unit L2 normalization transforms cosine similarity into a single fast dot-product operation (`np.dot(embeddings, query_vec)`).
3. **Conceptual Generalization**: Unlike lexical search (BM25) which requires verbatim keyword matches, the dense embedding captures legal concepts where synonyms or paraphrases are used (e.g., associating "personal liberty" with "preventive detention", "Article 21", or "incarceration").

### C. Honest Distinction: Pretrained vs. Legally Specialized
- **Crucial Clarification**: `all-MiniLM-L6-v2` is a **general-domain sentence embedding model**. It was **NOT** trained or fine-tuned specifically on Indian Supreme Court judgments or Indian statutory language (e.g., IPC, CrPC, CPC).
- **Zero-Shot Evaluation**: In this phase, no supervised fine-tuning or domain adaptation was performed. It operates purely zero-shot.
- **Specific Strengths**: Conceptual similarity, colloquial query phrasing, paraphrastic legal reasoning.
- **Known Limitations**: Does not inherently understand Indian statutory shorthand (e.g., interpreting alphanumeric section numbers like `Section 498A` or procedural orders like `Order VII Rule 11` as distinct legal remedies).

---

## 3. Architecture & Indexing Workflow

### A. Batch Embedding Pipeline
The builder (`SemanticRetriever.build`) implements defensive memory handling and gradient suppression:
- **Gradient Isolation**: `torch.inference_mode()` disables autograd graphs and backward tracking.
- **Device Support**: Auto-detects Apple Silicon Metal (`mps`), CUDA, or fallback CPU.
- **Batching**: Groups chunks into batches of 256 items to prevent memory spikes.
- **L2 Normalization**: Embeddings are normalized to unit Euclidean length ($\|\mathbf{v}\|_2 = 1.0$), ensuring that dot product directly equals cosine similarity:
  $$\text{CosineSim}(\mathbf{q}, \mathbf{d}) = \mathbf{q} \cdot \mathbf{d} \quad \text{where } \|\mathbf{q}\|_2 = 1, \|\mathbf{d}\|_2 = 1$$

### B. Serialization Schema
Artifacts are stored under `data/indexes/semantic/`:

| Artifact | File Name | Size on Disk | Format | Description |
| :--- | :--- | :--- | :--- | :--- |
| **Embeddings** | `chunk_embeddings.npy` | **108.61 MB** | NumPy Binary (`float32`) | $70,711 \times 384$ dense matrix of normalized vectors. |
| **Catalog** | `chunk_catalog.parquet` | **61.53 MB** | Apache Parquet (Snappy) | 70,711 rows containing `chunk_id`, `document_key`, offsets, page bounds, and chunk text. |
| **Manifest** | `index_manifest.json` | **361 bytes** | JSON | Corpus SHA-256 fingerprint, model ID, dimension, normalization flag, build timestamp. |
| **Total** | `data/indexes/semantic/` | **162.26 MB** | — | Fully self-contained deployable index. |

---

## 4. Performance & Resource Benchmarks

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **Total Corpus Chunks** | **70,711** | Extracted from `data/processed/legal_chunks.parquet` |
| **Successfully Indexed Chunks** | **70,711** | **100.0% coverage** |
| **Skipped / Discarded Chunks** | **0** | No missing data or dropped passages |
| **Canonical Judgments Represented** | **2,488** | 100% matched to `source_lookup.parquet` |
| **Vector Dimensions** | **384** | Standard MiniLM dimension |
| **Embedding Normalization** | **L2 (Unit Euclidean)** | Verified $\|\mathbf{v}\|_2 \approx 1.0 \pm 10^{-5}$ |
| **Full Build Time** | **386.64 seconds (~6.4 min)** | Batch size 256 on Apple Silicon M-series GPU (`mps`) |
| **Throughput During Build** | **~183 chunks / second** | Stable throughput across all 277 batches |
| **Total Index Disk Size** | **162.26 MB** | Highly compact, portable across environments |
| **Index Cold Reload Time** | **~0.42 seconds** | Memory-mapped load of `.npy` and catalog Parquet |
| **Query Matrix Dot Product Time** | **~2.8 milliseconds** | $1 \times 384 \cdot 384 \times 70,711$ matrix multiplication |
| **End-to-End Query Latency (CLI)** | **~350–700 ms** | Includes model init, text encoding, ranking & metadata join |

---

## 5. Verification & Test Suite Execution

All unit tests in [`tests/retrieval/test_semantic.py`](file:///Users/angelrao/Desktop/LawLingo/tests/retrieval/test_semantic.py) were executed:

```bash
python3 -m unittest tests/retrieval/test_semantic.py -v
```

### Test Suite Results:
- `test_01_embedding_generation`: **PASSED** (Verifies valid embedding generation on synthetic corpus)
- `test_02_dimensions_and_normalization`: **PASSED** (Checks shape `(N, 384)` and unit L2-norms)
- `test_03_serialization_and_reload`: **PASSED** (Verifies roundtrip save and load parity)
- `test_04_chunk_to_document_mapping`: **PASSED** (Verifies metadata join with `source_lookup.parquet`)
- `test_05_similarity_score_ordering`: **PASSED** (Verifies descending cosine similarity ranking)
- `test_06_empty_and_whitespace_queries`: **PASSED** (Verifies safe handling of empty or blank strings)
- `test_07_invalid_top_k`: **PASSED** (Verifies clamping and validation for negative or zero top-K)
- `test_08_missing_optional_metadata`: **PASSED** (Verifies robustness when metadata fields are null)
- `test_09_empty_text_handling`: **PASSED** (Verifies zero vector assignment for whitespace chunks)
- `test_10_document_level_aggregation`: **PASSED** (Verifies max-pooling score aggregation and evidence retention)
- `test_11_reproducibility`: **PASSED** (Verifies identical scores across repeated inferences)
- `test_12_manifest_validation`: **PASSED** (Verifies manifest fields and SHA-256 fingerprinting)

**Result**: `Ran 12 tests in 19.321s — OK`

---

## 6. Smoke-Test Query Retrieval Results

To demonstrate semantic retrieval capabilities on the live corpus, the five required legal queries were run with document-level aggregation:

### Query 1: `"anticipatory bail and personal liberty"`
- **Rank 1 (Cosine: 0.7653)**: *Anna Waman Bhalerao v. State of Maharashtra* (`[2025] 9 S.C.R. 982`, Page 21)
  - *Evidence Passage*: *"known as 'anticipatory bail' was carefully considered by us. Though there is a conflict of judicial opinion about the power of a court to grant anticipatory bail, the majority view is that there is no such power under the existing provisions of the Code. The necessity for granting anticipatory bail arises mainly because sometimes..."*
- **Rank 2 (Cosine: 0.7460)**: *Priya Indoria v. State of Karnataka and Ors.* (`[2023] 15 S.C.R. 525`, Page 63)
  - *Evidence Passage*: *"anticipatory bail. Otherwise, in a deserving case, there is likelihood of denial of personal liberty as well as access to justice for, by the time the person concerned approaches the Court of competent jurisdiction to seek anticipatory bail, it may well be too late as he may be arrested..."*

### Query 2: `"Article 21 right to life and personal liberty"`
- **Rank 1 (Cosine: 0.7827)**: *Kaushal Kishor v. State of Uttar Pradesh & Ors.* (`[2023] 8 S.C.R. 581`, Page 81)
  - *Evidence Passage*: *"and personal liberty. After giving the matter my earnest consideration, I am of the opinion that a fundamental right under Article 19 or 21 may not be invoked against a non-State actor..."*
- **Rank 2 (Cosine: 0.6675)**: *K. Umadevi v. Government of Tamil Nadu & Ors.* (`[2025] 5 S.C.R. 2704`, Page 9)
  - *Evidence Passage*: *"We need to examine the correctness or otherwise of the decision of the Division Bench in view of the settled legal position regarding compassionate appointment and right to livelihood under Article 21..."*

### Query 3: `"Section 498A cruelty and matrimonial disputes"`
- **Rank 1 (Cosine: 0.7120)**: *Sh. Rakesh Raman v. Smt. Kavita* (`[2023] 3 S.C.R. 552`, Page 11)
  - *Evidence Passage*: *"The Court relied on the definition of cruelty in matrimonial relationships in Halsbury’s Laws of England: 'The cruelty must be of the type which will satisfy the conscience of the court that the marriage cannot be saved'..."*
- **Rank 2 (Cosine: 0.7059)**: *Smt. Roopa Soni v. Kamalnarayan Soni* (`[2023] 14 S.C.R. 871`, Page 7)
  - *Evidence Passage*: *"human beings there is no limit to the kind of conduct which may constitute cruelty. New type of cruelty may crop up in any case... Matrimonial relationships require mutual respect and dignity..."*

### Query 4: `"quashing of criminal proceedings"`
- **Rank 1 (Cosine: 0.7623)**: *S.N. Vijaylakshmi & Ors. v. State of Karnataka* (`[2025] 7 S.C.R. 1928`, Page 1)
  - *Evidence Passage*: *"[Paras 34, 37, 39-42, 47, 48] Abuse of Process of Law – Code of Criminal Procedure, 1973 – s.482 – Inherent powers of High Court – Quashing of criminal proceedings – Dispute between parties predominantly civil in nature..."*
- **Rank 2 (Cosine: 0.7365)**: *Ramji Lal Bairwa & Anr. v. State of Rajasthan* (`[2024] 11 S.C.R. 641`, Page 20)
  - *Evidence Passage*: *"inherent jurisdiction. In compounding of offences, power of High Court under Section 482 CrPC to quash criminal proceedings where dispute is purely private..."*

### Query 5: `"principles governing regular bail"`
- **Rank 1 (Cosine: 0.7001)**: *Md. Asfak Alam v. State of Jharkhand & Anr.* (`[2023] 10 S.C.R. 1184`, Page 14)
  - *Evidence Passage*: *"principles governing grant of regular bail, pre-trial detention cannot be punitive in nature. Where custodial interrogation is no longer required, bail ought to be granted..."*
- **Rank 2 (Cosine: 0.6960)**: *Anna Waman Bhalerao v. State of Maharashtra* (`[2025] 9 S.C.R. 982`, Page 21)
  - *Evidence Passage*: *"considerations while dealing with applications for regular bail or anticipatory bail..."*

---

## 7. How to Reproduce & Run CLI

### A. Run Semantic Search CLI
```bash
# Search chunks with terminal formatting
python3 scripts/search_semantic.py --query "anticipatory bail and personal liberty" --top-k 10

# Search at document level with JSON output
python3 scripts/search_semantic.py --query "Article 21 right to life" --mode document --format json

# Save search results to a file
python3 scripts/search_semantic.py --query "quashing of criminal proceedings" --top-k 5 --output-file results.json
```

### B. Run Unit Tests
```bash
python3 -m unittest tests/retrieval/test_semantic.py -v
```

### C. Run Comparative Evaluation Workflow
```bash
python3 scripts/compare_retrieval.py --top-k 10
```
