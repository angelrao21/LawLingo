# LawLingo — File & Directory Guide

> **Audience:** Anyone navigating the LawLingo repository for development, auditing, or research.  
> **Purpose:** Explains what every important folder, data file, model checkpoint, and source code module does, how files connect, and which files are active vs. legacy/experimental.

---

## 1. Quick Data Formats Primer (For Beginners)

Before inspecting the directory tree, let's understand the file formats used in this project:

| File Extension | What It Stands For | Everyday Analogy | Why LawLingo Uses It |
| :--- | :--- | :--- | :--- |
| **`.parquet`** | Apache Parquet (Columnar Storage) | A hyper-organized digital filing cabinet where you can pull out just one column (e.g., all Case IDs) without opening the whole file. | Extremely fast read speeds and 80% compression over CSV. Stores our 70,711 chunks and metadata. |
| **`.csv`** | Comma-Separated Values | A simple plain-text spreadsheet table separated by commas. | Human-readable tables for evaluation reports and benchmark query sets. |
| **`.json` / `.jsonl`** | JavaScript Object Notation (Lines) | Labeled sticky notes with keys and values (`{"name": "value"}`). JSONL has one JSON note per line. | Universal data exchange format for API responses, model configs, and annotation tasks. |
| **`.pkl`** | Python Pickle | Freezing a live Python object in carbonite so you can unfreeze it later. | Saves the precomputed `BM25Okapi` inverted index class (`bm25_model.pkl`) to disk. |
| **`.npy`** | NumPy Array | A dense grid of raw numbers saved in binary format. | Stores the $70,711 \times 384$ embedding matrix (`chunk_embeddings.npy`) for vector search. |
| **`.safetensors`** | Hugging Face SafeTensors | Secure, fast container for neural network weights without executing arbitrary code. | Stores the neural weights of fine-tuned InLegalBERT models (`model.safetensors`). |

---

## 2. Repository Directory Map

```
LawLingo/
├── app/                        # Production FastAPI REST Backend
├── frontend/                   # React.js 18 + Vite + Tailwind CSS + Framer Motion UI
├── src/                        # Core Python Engine (Retrieval, NLP, Intelligence, Explainability)
├── scripts/                    # Command-line tools, evaluations, and demonstration scripts
├── models/                     # Fine-tuned InLegalBERT Checkpoints & Tokenizers
├── data/                       # All data tiers (Raw, Processed, Indexes, Training, Reports)
├── tests/                      # 189 passing unit, integration, and regression tests
├── docs/                       # Architectural documentation and guides
└── requirements.txt            # Python dependencies
```

---

## 3. Detailed Walkthrough of Source Code (`src/`)

### 3.1 `src/retrieval/` — Information Retrieval Engine
- `bm25_retriever.py`: Implements `BM25Retriever` using `rank-bm25` (BM25Okapi, $k_1=1.5, b=0.75$). Contains `legal_tokenize()`, custom inverted index building, saving/loading, and document candidate retrieval.
- `semantic_retriever.py`: Implements `SemanticRetriever` using `sentence-transformers/all-MiniLM-L6-v2`. Computes 384-dimensional dense vectors and cosine similarities.
- `hybrid_retriever.py`: Implements `HybridRetriever`, combining BM25 and Semantic search via Cormack's Reciprocal Rank Fusion ($k=60$). Provides document-level score aggregation and diversification.

### 3.2 `src/pipeline/` — Neural Model Inference
- `ner_inference.py`: Implements `LegalNERInferenceService` loading `models/legal_ner_inlegalbert/best_tuned_checkpoint`. Features BIO decoding with token-to-word boundary alignment (`enc.word_ids()`) to prevent subword fragmentation.
- `rhetorical_inference.py`: Implements `RhetoricalRoleInferenceService` loading `models/rhetorical_roles_inlegalbert/best_tuned_checkpoint`. Categorizes paragraphs into 7 discourse roles.
- `integrated_pipeline.py`: Implements `LawLingoPipeline`, tying paragraph segmentation, NER, and rhetorical inference into a single call.

### 3.3 `src/citation/` — Precedent Extraction & Normalization
- `patterns.py`: Regular expressions capturing Indian legal citation formats (SCR, INSC, SCC, AIR, ILR, DLT, GLR, Scale).
- `models.py`: Data models (`ExtractedCitation`, `MatchStatus`, `CaseCitationSubtype`).
- `normalizer.py`: Normalizes citations into standard Indian legal reporter formats.
- `matcher.py`: Resolves extracted citation strings against the 2023–2025 corpus lookup index (`source_lookup.parquet`).
- `extractor.py`: High-level extraction pipeline combining regex extraction and corpus matching.

### 3.4 `src/intelligence/` — Knowledge Graph & Relational Intelligence
- `entity_intelligence.py`: Deduplicates statutes and sections, resolves parent statutes, and enforces the constitutional rule (provisions under Constitution are Articles, codes are Sections).
- `citation_intelligence.py`: Builds directed case-to-case citation networks, classifying intra-corpus vs. external precedents.
- `rhetorical_intelligence.py`: Organizes paragraphs by discourse roles and selects representative ratio decidendi excerpts.
- `case_graph.py`: Lightweight in-memory directed relational graph linking judgments, parties, courts, statutes, and citations.
- `legal_intelligence_service.py`: Unified facade orchestrating retrieval, intelligence modules, and judgment loading from disk.

### 3.5 `src/explainability/` — Search Explainer
- `search_explainer.py`: Core production explainer. Executes hybrid search, query analysis, RRF score attribution, verified character offset checks, and inter-case citation network detection.
- `models.py`: Dataclasses defining `ExplainableSearchResponse`, `ExplainableJudgmentResult`, `RetrievalComponentExplanation`, and `ProvenanceMetadata`.

### 3.6 `src/preprocessing/` — Corpus Processing Pipeline
- `extract_text.py`: Page-by-page PDF text extraction using PyMuPDF (`fitz`), preserving `===== PAGE N =====` markers.
- `run_corpus_pipeline.py` & `pipeline_2025.py`: Batch pipelines converting raw PDFs into clean preprocessed text files.

### 3.7 `src/annotation/` & `src/models/` — Training & Evaluation Infrastructure
- `src/annotation/`: Label Studio import/export, inter-annotator agreement (Cohen's Kappa), and NER BIO conversion.
- `src/models/ner/` & `src/models/rhetorical/`: PyTorch training loops, loss functions with class weighting, and evaluation metrics (Micro-F1, Lenient-F1, confusion matrices).

---

## 4. Detailed Walkthrough of Data Files (`data/`)

### 4.1 Processed Data (`data/processed/`)
- `source_lookup.parquet` (274 KB): Fast hash table of all 2,488 Supreme Court judgments mapping `document_key` $\to$ case name, year, citation, bench, and dates. Read by citation matchers and API routes.
- `legal_chunks.parquet` (61.5 MB): 70,711 passages (512 tokens with 64 overlap) generated from the corpus.
- `metadata_2023_2025.parquet` (2.8 MB): Comprehensive official metadata for all judgments downloaded from AWS Open Data.
- `preprocessed/` (yearly subfolders `2023/`, `2024/`, `2025/`): 2,488 preprocessed text files named `{document_key}_FINAL_PREPROCESSED.txt`. This is the authoritative text referenced for character offsets and full-text reading.
- `text/`: 2,489 raw un-cleaned text files as initially extracted from PDFs.

### 4.2 Retrieval Indexes (`data/indexes/`)
- `data/indexes/bm25/`:
  - `bm25_model.pkl` (112 MB): Serialized `BM25Okapi` class containing inverted index pointers and term statistics.
  - `chunk_catalog.parquet` (61.5 MB): Fast chunk metadata lookup table.
  - `index_manifest.json`: Configuration record ($k_1=1.5, b=0.75$, token count).
- `data/indexes/semantic/`:
  - `chunk_embeddings.npy` (108 MB): Dense float32 matrix ($70,711 \times 384$).
  - `chunk_catalog.parquet` (61.5 MB): Matching chunk metadata table.
  - `index_manifest.json`: Embedding model name, dimension (384), normalization settings.

### 4.3 Training & Verification Datasets (`data/training/` & `data/evaluation/`)
- `data/training/verified/`: Cleaned and verified training splits for LegalNER and Rhetorical Roles.
- `data/evaluation/ground_truth_testset.csv`: Verified held-out test split of 5 isolated judgments used for controlled model benchmarking.
- `data/evaluation/citation_benchmark_gold.json`: Human-verified golden citation pairs.

---

## 5. Detailed Walkthrough of Model Checkpoints (`models/`)

### 5.1 `models/legal_ner_inlegalbert/best_tuned_checkpoint/`
- `model.safetensors` (90.3 MB): PyTorch weights for InLegalBERT with a token classification head over 17 BIO classes (`O`, `B-PERSON`, `I-PERSON`, `B-STATUTE`, `I-STATUTE`, etc.).
- `config.json`: Model architecture specifications, label-to-id mappings, and dropout rates.
- `tokenizer.json` & `tokenizer_config.json`: WordPiece vocabulary and subword tokenization rules.

### 5.2 `models/rhetorical_roles_inlegalbert/best_tuned_checkpoint/`
- `model.safetensors` (90.8 MB): PyTorch weights for InLegalBERT with a sequence classification head over 7 discourse roles (`FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`).
- `config.json`: 7-class label dictionary and hidden dimensions.
- `tokenizer.json`: Matching tokenizer files.

---

## 6. Active Entry Points vs. Legacy / Outdated Files

### 6.1 Primary Active Entry Points
1. **Full-Stack Production Server:**
   ```bash
   python3 app/main.py
   ```
   Hosts both FastAPI REST APIs and compiled React web application at `http://localhost:8000`.
2. **Complete 8-Stage System Demonstration:**
   ```bash
   python3 scripts/run_all_demo.py
   ```
   Demonstrates corpus verification, model inference, retrieval evaluation, live hybrid search, and explainability in ~18 seconds.
3. **CLI Hybrid Legal Search:**
   ```bash
   python3 scripts/search_hybrid.py --query "anticipatory bail" --top-k 5
   ```
4. **Full Test Suite:**
   ```bash
   python3 -m unittest discover -s tests -p "test_*.py"
   ```
   Executes all 189 unit, integration, and regression tests.

### 6.2 Secondary Active Tools
- `scripts/run_explainable_search.py`: Standalone CLI tool demonstrating explainable search output.
- `scripts/build_bm25_index.py` & `scripts/build_semantic_index.py`: Index regeneration scripts.

### 6.3 Legacy / Outdated / Experimental Files
The repository contains artifacts from earlier development phases:
- `data/processed/preprocessed_demo/`: Minimal 3-file folder used during initial proof-of-concept testing (superseded by `data/processed/preprocessed/`).
- `scripts/demo_progress.py` & `scripts/demo_search_top5.py`: Early retrieval demo scripts (superseded by `scripts/run_all_demo.py` and `app/main.py`).
- `notebooks/`: Empty directory created during initial project scaffolding.
- `dateutil/`: Local directory artifact; date parsing is handled in `src/citation/`.
- `label_studio_data/`: Local cache directory from initial annotation pilot exports.

