# LawLingo: Academic Legal Case Retrieval Project

LawLingo is an academic NLP + Information Retrieval (IR) system designed to retrieve previously decided Supreme Court of India judgments relevant to a given user's legal case based on facts, issues, statutes, and legal reasoning.

## Important Project Principles
- **No Large Language Models (LLMs)**: LawLingo relies exclusively on classical NLP, Information Retrieval algorithms (e.g. BM25, TF-IDF), domain-specific embedding representations, and structured legal metadata extraction.
- **No Generative AI / RAG**: LawLingo directly presents verified citations, case titles, metadata, and exact relevant passages from official Supreme Court judgments.

## Initial Corpus (Phase 1)
- **Source**: Official Indian Supreme Court Judgments dataset on AWS Open Data (`s3://indian-supreme-court-judgments/`)
- **Years Selected**: 2023, 2024, 2025
- **Court**: Supreme Court of India
- **Total Judgments**: 2,535 cases

## Phase 12: Modern Web Application (FastAPI + React)

LawLingo includes a courtroom-themed web application providing interactive hybrid legal search, LegalNER visualization, rhetorical role segmentation, precedent citation networks, and mathematical explainability.

### 1. Single-Command Production Execution
Run both the compiled React frontend and the FastAPI REST backend from a single unified server:
```bash
python3 app/main.py
```
Open **`http://localhost:8000`** in any web browser.

### 2. Full-Stack Development Execution

**Backend (FastAPI):**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API Documentation: **`http://localhost:8000/docs`**

**Frontend (React + Vite + Tailwind CSS):**
```bash
cd frontend
npm install
npm run dev
```
Development Server: **`http://localhost:5173`** (automatically proxies `/api` to port 8000).

To re-compile the production frontend build:
```bash
cd frontend
npm run build
```

### 3. API Endpoints
- `GET  /api/health` — System status, corpus count (2,488 cases, 70,711 chunks), and model specifications.
- `GET  /api/sample-queries` — Curated Indian Supreme Court research queries.
- `POST /api/search` — Executes hybrid RRF search with LegalNER, rhetorical roles, and explainability.
- `GET  /api/judgment/{case_id}` — Retrieves authentic preprocessed judgment text and metadata.
- `GET  /api/judgment/{case_id}/citations` — Extracts intra-corpus and external citations.

---

## Directory Structure
```
LawLingo/
├── data/
│   ├── raw/
│   │   ├── metadata/       # Yearly metadata Parquet files
│   │   └── judgments/      # Downloaded PDF judgments (subsequent phases)
│   ├── processed/          # Merged corpus datasets (Parquet + CSV)
│   └── reports/            # Markdown exploration reports, stats JSON, sample CSVs
├── src/
│   └── data/
│       └── explore_dataset.py  # Reproducible dataset exploration script
├── notebooks/              # Jupyter notebooks for interactive analysis
├── tests/                  # Unit and integration test suites
├── app/                    # Web application frontend & retrieval engine backend
├── requirements.txt
└── README.md
```

## Setup & Execution

### Prerequisites
- Python 3.10+
- AWS CLI (for fetching public AWS Open Data bucket objects using `--no-sign-request`)
  - macOS installation: `brew install awscli` or official PKG installer.

### Quick Start
1. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```

2. Run the dataset exploration script:
   ```bash
   python3 src/data/explore_dataset.py
   ```

This will automatically download metadata for 2023–2025 from public S3, generate exploratory reports, export summary statistics, and construct sample CSV datasets.
