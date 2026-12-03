# LawLingo: Dual-Pipeline Legal NLP & Precedent Retrieval Platform

**LawLingo** is an end-to-end Legal Natural Language Processing (NLP) and Information Retrieval (IR) platform for **Supreme Court of India** judgments (`2023–2025`, `2,488` judgments, `70,711` chunks). It combines a **100% LLM-free NLP retrieval & document intelligence pipeline** with an **independent 3-stage Gemini LLM retrieval pipeline** (`gemini-3-flash-preview`), served through a FastAPI backend and an 8-page React + Tailwind + Recharts analytics dashboard.

---

## Key Features

- **7 LLM-Free NLP Precedent Retrieval Methods:** BoW, TF-IDF, BM25 (`legal_tokenize`), Pretrained SBERT (`all-MiniLM-L6-v2` 384-d), BM25 + SBERT + Reciprocal Rank Fusion (RRF), Supervised Logistic Regression Reranker, and **Rhetorical-Role-Aware & Legal-Entity-Enhanced Hybrid Retrieval (`rr_entity_hybrid`)**.
- **Independent 3-Stage LLM Pipeline (`gemini-3-flash-preview`):** Stage 1 legal structure & query extraction → Stage 2 corpus discovery & strict `source_lookup.parquet` anti-hallucination validation → Stage 3 LLM relevance scoring & reranking, with async job polling and explicit `live_llm` / `partial_live_with_fallback` / `offline_fallback` status tracking.
- **Temporal Leakage Prevention:** Strict `decision_date <= query_date` filtering across both NLP and LLM pipelines when a query date is supplied.
- **PyMuPDF Document Intelligence:** Page-referenced PDF text extraction, 8-class LegalNER, 7-class Rhetorical Role segmentation, deterministic extractive summarization, legal relation extraction, and intra-corpus citation resolution.
- **Interactive 8-Page Dashboard:** Overview, Precedent Search (with side-by-side NLP vs. LLM comparison), Document Intelligence (with 1-click authentic SC judgment PDF demos), NLP Laboratory, Model Training, Research & Evaluation, Citation Network, and Case Explorer.

---

## Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & API** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2, PyMuPDF (`pymupdf`), `TTLCache`, `ThreadPoolExecutor` |
| **NLP & ML** | PyTorch, Hugging Face `transformers`, `sentence-transformers/all-MiniLM-L6-v2`, `rank-bm25`, `scikit-learn`, `spaCy`, `NLTK`, Pandas, PyArrow, NumPy |
| **LLM Integration** | Google Gemini API (`gemini-3-flash-preview` via `.env`, exponential backoff retry, offline fallback) |
| **Frontend** | React 18, Vite 6, Tailwind CSS 3, Recharts 3, Framer Motion, Lucide React |
| **Testing & Audit** | Python `unittest` (149 tests), FastAPI `TestClient`, Playwright Headless Chrome |

---

## Project Structure

```text
LawLingo/
├── app/                        # FastAPI backend (main.py, services.py, routers/)
│   ├── routers/
│   │   ├── analysis.py         # /api/analyze/pdf, /api/analyze/text, /api/nlp/lab
│   │   ├── metadata.py         # /api/models/metadata, /api/benchmarks, /api/cases, /api/citations/network
│   │   └── retrieval.py        # /api/nlp/search, /api/compare, /api/llm/jobs
│   ├── main.py                 # App entrypoint & static React bundle serving
│   └── services.py             # BackendEngine, TTLCache, async LLM job manager
├── src/                        # Core NLP, IR, Intelligence, Citation & LLM modules
│   ├── annotation/             # BIO converter, Label Studio export, IAA & adjudication
│   ├── citation/               # Regex patterns, normalizer, extractor, intra-corpus matcher
│   ├── data/                   # Corpus exploration & consistency auditing
│   ├── explainability/         # Search explainability schema & scoring breakdown
│   ├── intelligence/           # Entity, rhetorical, citation & case-graph services
│   ├── llm/                    # Independent 3-stage Gemini client, prompt builder & corpus validator
│   ├── models/                 # Fine-tuned NER & Rhetorical Role inference/training wrappers
│   ├── pipeline/               # Integrated document analysis pipeline
│   ├── preprocessing/          # AWS Open Data PDF ingestion & chunking pipeline
│   └── retrieval/              # BoW, TF-IDF, BM25, SBERT, RRF, LR Reranker, RR+Entity Hybrid
├── frontend/                   # React + Vite + Tailwind + Recharts dashboard
│   ├── src/pages/              # 8 dashboard pages
│   └── dist/                   # Production Vite build served by FastAPI
├── scripts/                    # Reproducible dataset prep, training & benchmark scripts
├── notebooks/                  # train_inlegalbert_colab.ipynb (Colab T4/A100 110M InLegalBERT)
├── models/                     # Saved checkpoints (MiniLM NER/RR, LR/NB baselines, LR reranker)
├── data/                       # Corpus parquet files, indexes, LegalEval splits & JSON reports
├── tests/                      # 149 unit, integration, API & E2E tests
├── docs/                       # Consolidated academic & technical documentation
├── requirements.txt            # Python dependencies
└── .env.example                # Environment variable template (GEMINI_API_KEY, LLM_MODEL)
```

---

## Installation & Setup

### 1. Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
```

### 2. Environment Variables (Optional for Live LLM)
```bash
cp .env.example .env
# Edit .env and set GEMINI_API_KEY=<your_key> if you want live Gemini retrieval.
# Without an API key, LawLingo automatically runs in offline_fallback mode.
```

### 3. Frontend Build (Already Pre-Built in `frontend/dist/`)
```bash
cd frontend
npm install
npm run build
cd ..
```

---

## Startup & Verification Commands

### Unified Production Launch (Recommended — Works Offline & After Restart)
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uvicorn app.main:app --host 127.0.0.1 --port 8000
```
- **Web Dashboard:** `http://127.0.0.1:8000`
- **Interactive Swagger API Docs:** `http://127.0.0.1:8000/docs`

### Development Mode (Hot Reload)
- Terminal 1 (Backend): `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload`
- Terminal 2 (Frontend): `cd frontend && npm run dev` (opens `http://localhost:5173`)

### Run Full Test Suite
```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests
```
*(Verified: `149` tests passing in `58.88s`.)*

---

## Documentation Index (`docs/`)

- [Project Report](docs/PROJECT_REPORT.md) — Full academic report (abstract, literature review, methodology, results, limitations)
- [Phase 10 Research Report](docs/PHASE_10_RESEARCH_REPORT.md) — Phase 10 model improvements, hard-negative study & validation results
- [System Architecture](docs/ARCHITECTURE.md) — Mermaid diagrams for system, NLP, training, retrieval & storage pipelines
- [NLP Concepts Mapping](docs/NLP_CONCEPTS.md) — Course syllabus alignment mapped to exact source files
- [Model Training](docs/MODEL_TRAINING.md) — Genuine training splits, hyperparameters, loss curves & evaluation metrics
- [Viva Preparation](docs/VIVA_PREPARATION.md) — 75 implementation-specific viva questions & answers
- [Demo Guide](docs/DEMO_GUIDE.md) — Structured 10-minute live demonstration script
- [Team Contributions](docs/TEAM_CONTRIBUTIONS.md) — Verified authorship & contribution confirmation table
- [Final Checklist](docs/FINAL_CHECKLIST.md) — Submission readiness, test evidence & disclosed limitations
