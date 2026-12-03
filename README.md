<div align="center">

<img src="docs/assets/lawlingo-logo.svg" alt="LawLingo Logo" width="76" height="76" />

# LawLingo

### *Justice is complex. Understanding it shouldn't be.*

<p>
  <strong>Grounded Dual-Pipeline Legal AI &amp; Precedent Intelligence for Indian Supreme Court Judgments</strong>
</p>

<p>
  <img src="https://img.shields.io/badge/Python-3.10%2B-111510?style=flat-square&logo=python&logoColor=C9B58A" alt="Python 3.10+" />
  <img src="https://img.shields.io/badge/FastAPI-0.110%2B-111510?style=flat-square&logo=fastapi&logoColor=C9B58A" alt="FastAPI" />
  <img src="https://img.shields.io/badge/React-18-111510?style=flat-square&logo=react&logoColor=C9B58A" alt="React 18" />
  <img src="https://img.shields.io/badge/PyTorch-Transformers-111510?style=flat-square&logo=pytorch&logoColor=C9B58A" alt="PyTorch & Transformers" />
  <img src="https://img.shields.io/badge/Three.js-GSAP-111510?style=flat-square&logo=threedotjs&logoColor=C9B58A" alt="Three.js & GSAP" />
  <img src="https://img.shields.io/badge/Gemini-3%20Flash-111510?style=flat-square&logo=google&logoColor=C9B58A" alt="Google Gemini" />
</p>

<p>
  <a href="#project-at-a-glance">At a Glance</a> •
  <a href="#website-showcase">Showcase</a> •
  <a href="#system-architecture">Architecture</a> •
  <a href="#dual-intelligence-pipelines">NLP vs. LLM</a> •
  <a href="#research-results-and-performance">Results</a> •
  <a href="#installation-and-getting-started">Get Started</a> •
  <a href="#api-documentation">API</a>
</p>

<br />

<img src="docs/assets/lawlingo-banner.svg" alt="LawLingo Branded Banner — Supreme Court of India Legal AI" width="100%" />

</div>

---

## Introduction

**LawLingo** is an AI-powered legal judgment retrieval and document intelligence platform built over **2,488 Supreme Court of India judgments (`2023–2025`)**. It pairs **seven deterministic, LLM-free Natural Language Processing (NLP) retrievers** and fine-tuned legal transformers with an **independent 3-stage Google Gemini pipeline**, ensuring every retrieved precedent, passage, and statutory citation is grounded in verified court records.

Through an editorial three-section web experience—**Home**, **AI Workspace**, and **Behind the AI**—LawLingo bridges practical legal research (conversational follow-ups, PyMuPDF PDF analysis, citation graphs, English/Hindi/Spanish support, and Simple/Technical modes) with reproducible academic evaluation.

---

## Project at a Glance

| Metric | Verified Value | Artifact / Evidence |
| :--- | :---: | :--- |
| **Supreme Court Judgments** | **2,488** | `data/processed/source_lookup.parquet` (`2023–2025`) |
| **Processed Legal Chunks** | **70,711** | `data/processed/legal_chunks.parquet` |
| **NLP Retrieval Methods** | **7** | BoW, TF-IDF, BM25, SBERT, RRF, LR Reranker v2, RR+Entity Hybrid |
| **Intelligence Modes** | **3** (+ Compare) | Smart AI, NLP Engine, LLM Engine |
| **Supported Languages** | **3** | English (`en`), Hindi (`हिन्दी`), Spanish (`Español`) |
| **Automated Tests** | **157 passing** | `python3 -m unittest discover tests` (`0` failures) |
| **Rhetorical Role Accuracy** | **70.24%** | `models/rhetorical_roles_minilm/phase10_checkpoint/` (`2,890` test sents) |
| **LegalNER Micro-F1** | **62.01% (`0.6201`)** | `models/legal_ner_minilm/best_tuned_checkpoint` (`949` test paragraphs) |

---

## Website Showcase

### Interactive Experience Walkthrough

<div align="center">
  <img src="docs/assets/lawlingo-demo.gif" alt="LawLingo Interactive Walkthrough — 3D Hero, Scroll Storytelling, AI Workspace, Citation Graph, and NLP Lab" width="92%" />
  <p><em>End-to-end walkthrough: Cinematic SVG intro, cursor-responsive 3D Scales of Justice, scroll storytelling, AI Workspace, PDF intelligence, NLP Lab, and NLP vs. LLM Arena.</em></p>
</div>

### Key Interface Views

| Cinematic Opening | Interactive 3D Homepage | Scroll-Driven Storytelling |
| :---: | :---: | :---: |
| <img src="docs/assets/screenshots/01_intro_opening.png" alt="LawLingo Cinematic SVG Intro" width="100%" /> | <img src="docs/assets/screenshots/02_hero_3d.png" alt="Interactive 3D Scales of Justice Hero" width="100%" /> | <img src="docs/assets/screenshots/03_scroll_storytelling.png" alt="GSAP Scroll Storytelling Chapters" width="100%" /> |

| Interactive Citation Universe | Conversational AI Workspace | PDF Document Intelligence |
| :---: | :---: | :---: |
| <img src="docs/assets/screenshots/04_citation_universe.png" alt="Interactive Supreme Court Citation Graph" width="100%" /> | <img src="docs/assets/screenshots/05_ai_workspace_chat.png" alt="AI Workspace Conversational Assistant" width="100%" /> | <img src="docs/assets/screenshots/06_document_intelligence.png" alt="PyMuPDF Document Intelligence and LegalNER" width="100%" /> |

| Interactive NLP Laboratory | NLP vs. LLM Arena | Model Training & Mobile View |
| :---: | :---: | :---: |
| <img src="docs/assets/screenshots/07_nlp_laboratory.png" alt="Live NLP Laboratory" width="100%" /> | <img src="docs/assets/screenshots/08_nlp_vs_llm_arena.png" alt="Split-Screen NLP vs LLM Arena" width="100%" /> | <img src="docs/assets/screenshots/09_model_training_research.png" alt="Model Training Curves and Slider" width="49%" /> <img src="docs/assets/screenshots/10_mobile_responsive.png" alt="Mobile Responsive Interface" width="49%" /> |

---

## Key Features

- **Conversational Legal AI:** Session-isolated chat with 7-class query intent detection (`precedent_retrieval`, `judgment_summarization`, `legal_concept_explanation`, `case_comparison`, `document_analysis`, `citation_exploration`, `follow_up_clarification`).
- **Intelligent Precedent Retrieval:** Supports 7 LLM-free NLP methods plus temporal filtering (`decision_date <= query_date`) to prevent future-case leakage.
- **Smart AI & Independent Engines:** Switch freely between **Smart AI**, **NLP Engine**, **LLM Engine**, and side-by-side **Compare** mode.
- **PDF Document Intelligence:** Page-referenced PyMuPDF extraction, 8-class **LegalNER**, 7-class **Rhetorical Role Classification**, extractive summaries, and relation triples.
- **Citation Validation & Interactive Network:** Regex citation normalization (`INSC`, `SCC`, `AIR`) verified against `source_lookup.parquet` (`1.0000` corpus validity) and zoomable **Citation Universe**.
- **Multilingual & Accessibility Modes:** English, Hindi, and Spanish UI + cross-lingual query/summary translation, paired with **Simple** vs. **Technical** explanation modes and `prefers-reduced-motion` support.
- **Behind the AI Exhibition:** Interactive **NLP Laboratory**, **Model Training** curves + Before/After comparison slider, **NLP vs. LLM Arena**, and **Research & Benchmarks**.
- **Cinematic 3D Web Experience:** First-visit GSAP SVG intro, lazy-loaded Three.js / React Three Fiber Scales of Justice with WebGL fallback, and GSAP `ScrollTrigger` storytelling.

---

## System Architecture

<div align="center">
  <img src="docs/assets/system-architecture.svg" alt="LawLingo Dual-Pipeline System Architecture" width="100%" />
</div>

<details>
<summary><strong>View Mermaid System Architecture Diagram</strong></summary>

```mermaid
flowchart TB
    UI["React 18 + Three.js + GSAP + Recharts<br/>(Home · AI Workspace · Behind the AI)"] -->|"REST JSON / Multipart PDF"| API["FastAPI Backend (app/main.py)"]
    API --> Asst["Conversational Router & Intent Detection<br/>(app/routers/assistant.py · conversation_engine.py)"]
    API --> Ret["7 LLM-Free NLP Retrievers<br/>(src/retrieval/)"]
    API --> LLM["Independent 3-Stage Gemini Pipeline<br/>(src/llm/)"]
    API --> Intel["PyMuPDF + LegalNER + Rhetorical Roles<br/>(src/intelligence/ · src/pipeline/)"]
    LLM -->|"CorpusValidator"| Store[("Corpus & Indexes<br/>2,488 Judgments · 70,711 Chunks<br/>Parquet · BM25 · 384-d SBERT")]
    Ret & Intel --> Store
```

</details>

---

## Dual Intelligence Pipelines

LawLingo implements **independent NLP and LLM pipelines** rather than relying solely on a generative API so retrieval remains fast (`~0.5s`), reproducible offline, free of API quota bottlenecks, and scientifically comparable against generative reasoning.

### Traditional NLP Pipeline (LLM-Free)

<div align="center">
  <img src="docs/assets/nlp-pipeline.svg" alt="LawLingo Traditional NLP Pipeline" width="100%" />
</div>

<details>
<summary><strong>View Mermaid NLP Pipeline</strong></summary>

```mermaid
flowchart LR
    Q["User Query"] --> Prep["legal_tokenize() & Preprocessing"]
    Prep --> Feat["TF-IDF / 384-d SBERT / Rhetorical Roles"]
    Feat --> Ret["BM25 & Semantic Retrieval"]
    Ret --> Fusion["Hybrid Fusion (RRF k=60 + Role Weights)"]
    Fusion --> Rerank["Optional Supervised LR Reranker v2"]
    Rerank --> Out["Verified Top-K Judgments"]
```

</details>

### Independent LLM Pipeline (`gemini-3-flash-preview`)

<div align="center">
  <img src="docs/assets/llm-pipeline.svg" alt="LawLingo Independent 3-Stage LLM Pipeline" width="100%" />
</div>

<details>
<summary><strong>View Mermaid LLM Pipeline</strong></summary>

```mermaid
flowchart LR
    Q["User Query"] --> Issues["Stage 1: Legal Issue & Query Extraction"]
    Issues --> Cand["Stage 2: Corpus Candidate Discovery"]
    Cand --> Val["CorpusValidator & Temporal Filter"]
    Val --> Score["Stage 3: LLM Relevance Scoring (0–10)"]
    Score --> Out["Grounded Response + Mode Badge"]
```

</details>

---

## Technology Stack

| Category | Technologies Used |
| :--- | :--- |
| **Frontend** | React 18, Vite 6, Tailwind CSS 3, JavaScript |
| **Backend** | Python 3.10+, FastAPI, Uvicorn, Pydantic v2 |
| **Natural Language Processing** | spaCy, Bag of Words, TF-IDF, BM25 (`rank-bm25`), Sentence Transformers |
| **Machine Learning & Deep Learning** | Scikit-learn, Logistic Regression, Multinomial Naive Bayes, PyTorch, `all-MiniLM-L6-v2`, Hugging Face Transformers |
| **Generative AI** | Google Gemini (`gemini-3-flash-preview`) |
| **Creative Frontend & Animations** | Three.js, React Three Fiber, Drei, GSAP, ScrollTrigger, Lenis, Framer Motion |
| **Data & Visualisation** | Parquet (`pyarrow`), NumPy, Recharts, SVG, PyMuPDF (`pymupdf`) |
| **Testing & Development** | Playwright, Python `unittest`, Git |

---

## Dataset and Model Training

- **Supreme Court Corpus (`2023–2025`):** `2,488` judgments (`2023: 849`, `2024: 745`, `2025: 894`) chunked into `70,711` page-referenced passages.
- **OpenNyAI / SemEval 2023 Task 6 (LegalEval):**
  - **LegalNER (`10,384` paragraphs):** Document-level split (`8,041` train / `1,394` val / `949` test; `19,361` entities across 8 canonical classes).
  - **Rhetorical Roles (`31,876` sentences, `274` cases):** Judgment-level split (`25,418` train / `3,568` val / `2,890` test).
- **Pretrained vs. Fine-Tuned Models:**
  - *Pretrained:* `sentence-transformers/all-MiniLM-L6-v2` (384-d semantic retrieval index) and `spaCy en_core_web_sm` (NLP Lab morphosyntax).
  - *Fine-Tuned Locally (`all-MiniLM-L6-v2`, CPU):* **LegalNER** (`0.6201` Micro-F1 vs. `0.2395` Heuristic baseline) and **Rhetorical Roles** (`70.24%` Accuracy on full `25,418` sentences vs. `64.95%` tuned Classical TF-IDF+LogReg and `64.36%` Multinomial NB).
  - *Supervised Reranking (`query_id`-disjoint `30` train / `10` val / `10` test queries):* **Supervised LR Reranker v2** (`C=0.05`, far-rank negatives, tuned RRF `k=40`) improved held-out `NDCG@10` from `0.1583` (`v1`) to `0.2006`.
  - *Note:* Active local transformer checkpoints use `MiniLM` (22M); [train_inlegalbert_colab.ipynb](notebooks/train_inlegalbert_colab.ipynb) is provided for optional 110M `law-ai/InLegalBERT` GPU training.

---

## Research Results and Performance

### Matched 8-Query Comparison (`Q002, Q006, Q007, Q008, Q009, Q015, Q016, Q018`)

Evaluated on identical held-out query IDs where live Gemini (`gemini-3-flash-preview`) completed without hitting the 20 requests/day free-tier cap:

| Method | Precision@5 | NDCG@10 | Latency |
|---|---:|---:|---:|
| NLP Hybrid Retrieval (`RR + Entity Hybrid`) | 0.1500 | 0.1680 | 574.07 ms |
| Supervised Reranker v2 | 0.1500 | 0.1475 | 492.75 ms |
| Live Gemini LLM (`live_llm`) | 0.1500 | 0.1495 | 15,886.92 ms |

Within this matched 8-query evaluation:
- **NLP hybrid retrieval was approximately 27.7× faster than live Gemini** (`574.07 ms` vs. `15,886.92 ms`).
- **NLP hybrid retrieval achieved approximately 12.4% higher relative NDCG@10 than live Gemini** (`0.1680` vs. `0.1495`), while maintaining `1.0000` corpus citation validity on both pipelines.

> **Evaluation Scope & Fallback Separation:** The remaining `2/10` held-out queries (`Q035`, `Q041`) triggered Gemini's `20/day` quota (`offline_fallback`: `P@5 = 0.1000`, `NDCG@10 = 0.4131`) and are kept strictly separate. Due to the small held-out test size (`N=8` matched / `N=10` total) and sparse relevance annotations (`~2.48` known relevant judgments per query across `2,488` cases), these findings should not be generalized beyond the evaluated queries.

<details>
<summary><strong>View Training &amp; Retrieval Evaluation Charts</strong></summary>

<br />

| Model Training Comparison (Before vs. Phase 10) | 10-Query NLP Retrieval Comparison (`NDCG@10`) |
| :---: | :---: |
| <img src="docs/assets/charts/phase10_model_comparison.svg" alt="Phase 10 Before vs After Model Comparison" width="100%" /> | <img src="docs/assets/charts/phase10_retrieval_ndcg10.svg" alt="Phase 10 Retrieval NDCG@10 Comparison" width="100%" /> |

</details>

---

## Installation and Getting Started

### Prerequisites

- **Python:** `3.10+` (verified on Python `3.14.0`)
- **Node.js & npm:** `Node 18+` (verified on Node `25.2.1` / npm `11.6.2`)
- **Optional:** Google Gemini API key (`GEMINI_API_KEY`) for live LLM synthesis; offline NLP retrieval and fallback work without a key.

```bash
# 1. Clone the repository and enter the project root
git clone <your-repo-url>
cd LawLingo

# 2. Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm

# 3. Configure environment variables (optional for live Gemini; offline fallback works without a key)
cp .env.example .env

# 4. Build the React frontend (pre-built in frontend/dist/)
cd frontend
npm install --legacy-peer-deps
npm run build
cd ..

# 5. Rebuild BM25 & SBERT indexes if not present locally (excluded from Git due to >100 MB size)
python3 scripts/build_bm25_index.py
python3 scripts/build_semantic_index.py

# 6. Launch the application with a single command
chmod +x start.sh
./start.sh
```

Once running on your machine (**local development URLs — not public cloud deployments**):
- **Local Web Application:** `http://127.0.0.1:8000`
- **Local Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

<details>
<summary><strong>Troubleshooting Guide (Offline Mode, Indexes, Frontend & Quota)</strong></summary>

- **Hugging Face offline errors:** `./start.sh` sets `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1` so locally cached models load without network calls.
- **Missing retrieval indexes:** If `data/indexes/bm25/` or `data/indexes/semantic/` are absent after cloning, run `python3 scripts/build_bm25_index.py` and `python3 scripts/build_semantic_index.py`.
- **Frontend bundle errors:** Always install with `npm install --legacy-peer-deps` inside `frontend/` before running `npm run build`.
- **Gemini `429` quota exhaustion:** Live Gemini free-tier limits (`20 req/day`) trigger automatic degradation to `offline_fallback` with explicit UI badges; all 7 NLP retrievers remain unaffected.

</details>

---

## Project Structure

```text
LawLingo/
├── app/                # FastAPI application, services, caching & REST routers
├── src/                # Core NLP, retrieval, citation, intelligence & LLM pipelines
├── frontend/           # React 18, Three.js, GSAP, Tailwind & Recharts web app
├── models/             # Trained MiniLM NER/RR checkpoints, baselines & LR Reranker v2
├── data/               # Corpus Parquet files, indexes, LegalEval splits & JSON reports
├── scripts/            # Reproducible preprocessing, training & evaluation scripts
├── notebooks/          # Google Colab T4/A100 GPU notebook for law-ai/InLegalBERT
├── tests/              # 157 automated unit, integration, API & E2E tests
├── docs/               # Consolidated documentation, visual assets & report archive
├── start.sh            # Single-command offline-safe production launcher
└── requirements.txt    # Python dependencies
```

---

## API Documentation

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `POST` | `/api/assistant/chat` | Conversational AI with intent detection, session memory & Smart/NLP/LLM modes |
| `POST` | `/api/nlp/search` | Deterministic LLM-free search across all 7 NLP methods + temporal cutoff |
| `POST` | `/api/compare` | Side-by-side independent NLP vs. 3-stage LLM comparison & Jaccard overlap |
| `POST` | `/api/llm/jobs` | Submit async 3-stage Gemini retrieval job (`GET /api/llm/jobs/{job_id}` to poll) |
| `POST` | `/api/analyze/pdf` | PyMuPDF page-referenced PDF extraction, LegalNER, Rhetorical Roles & summary |
| `POST` | `/api/nlp/lab` | Live tokenization, lemmatization, POS/dependency, BoW/TF, NER & 384-d vectors |
| `GET` | `/api/citations/network` | Interactive intra-corpus Supreme Court citation graph |
| `GET` | `/api/benchmarks` | Genuine Phase 3, Phase 4, Phase 7 & Phase 10 evaluation metrics |
| `GET` | `/api/models/metadata` | Saved training logs, hyperparameters & model metadata |

---

## Testing and Reliability

- **Automated Backend & API Suite:** `157` passing Python tests (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests`, `0` failures).
- **Playwright Browser Verification:** Verified desktop (`1440×900`), tablet (`768×1024`), and mobile (`390×844`) layouts, `prefers-reduced-motion: reduce`, 3D hero fallback, conversational follow-ups, PDF upload, EN/HI/ES switching, and Simple/Technical modes with `0` console, page, or HTTP errors.
- **Security & Quota Resilience:** `.env` and API keys are gitignored (`0` keys in source or Git history); Gemini `429` quota exhaustion degrades cleanly to `offline_fallback` with explicit UI badges.

---

## Research Limitations and Future Scope

- **Corpus & Benchmark Size:** Limited to Supreme Court judgments from `2023–2025` (`2,488` cases) and a `50`-query benchmark with sparse relevance annotations (`96` unverified candidate pairs exported in `data/evaluation/phase10_human_annotation_queue.csv` for human grading).
- **Hardware & API Quotas:** Local CPU training constrained transformer fine-tuning to 22M `MiniLM` rather than 110M `law-ai/InLegalBERT` (supported via Colab GPU notebook); Gemini free-tier quota (`20 req/day`) capped live testing at `8/10` queries.
- **Future Scope:** Fine-tuning `law-ai/InLegalBERT` on GPU, expanding human-verified relevance annotations, indexing additional court years, and optional cloud deployment.

> **Legal-Information Disclaimer:** LawLingo is an academic and legal research prototype. Retrieval scores measure textual and rhetorical similarity rather than probability of legal success, and outputs do not constitute legal advice.

---

## Academic Context and Contributors

- **Course:** CSE2707 — Natural Language Processing and Text Analytics
- **Institution:** BML Munjal University (`2026–2027`)
- **Contributor Metadata:** Repository commits authored by `angelrao21`; see [docs/TEAM_CONTRIBUTIONS.md](docs/TEAM_CONTRIBUTIONS.md) for team confirmation slots.
- **Community & Governance:** [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [CITATION.cff](CITATION.cff)
