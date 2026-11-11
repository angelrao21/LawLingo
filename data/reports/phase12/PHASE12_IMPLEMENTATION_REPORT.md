# LawLingo — Phase 12 Implementation Report: Full-Stack Web Application

**Report Identifier:** `PHASE12-IMPLEMENTATION-REPORT-20261103`  
**Date:** November 3, 2026  
**Auditor / Lead Engineer:** Senior Full-Stack Developer & Legal NLP Systems Architect  
**Corpus:** 2,488 Supreme Court of India Judgments (2023–2025) across 70,711 indexed passages  
**Status:** **COMPLETE — 100% PRODUCTION READY**

---

## 1. Executive Summary

Phase 12 delivers a complete, modern, interactive, and courtroom-themed web application for **LawLingo — Legal Document Intelligence Framework**. The application seamlessly integrates the underlying Python information retrieval and neural NLP pipeline with a modern React.js frontend powered by Tailwind CSS, Framer Motion, and Lucide React.

The web application connects directly to the working Python pipeline:
- **Zero Mock Data:** Every search query reaches the authentic hybrid retrieval engine (`BM25Okapi` + `all-MiniLM-L6-v2` dense embeddings fused via `Reciprocal Rank Fusion`).
- **Deep Legal Intelligence:** Top-ranked candidates are dynamically enriched with InLegalBERT LegalNER (8 entity classes), InLegalBERT Rhetorical Role Classification (7 discourse roles), and deterministic citation network resolution.
- **Explainability:** Each result presents a mathematical decomposition of BM25 and Semantic contributions, query term overlap, character-offset-verified paragraphs, and inter-case precedent citations.
- **Dual Search Architecture:** Features a working, available **NLP Pipeline Search Box** alongside a clearly disabled, transparently designated **LLM Model Search Box** marked as **Coming Soon**.
- **Unified Deployment:** The production server runs on FastAPI (`python3 app/main.py`), hosting both the REST API endpoints (`/api/*`) and serving the compiled single-page React application (`/`) with zero external proxy dependencies.

---

## 2. System Architecture

```
┌──────────────────────────────────────────────────────────────────────────────────┐
│                             REACT.JS FRONTEND (Vite)                             │
│                                                                                  │
│   Navbar (Corpus Health Pill) • Hero (Animated Scales of Justice & Case Cards)    │
│   ┌──────────────────────────────────┐    ┌──────────────────────────────────┐   │
│   │   SEARCH BOX 1: NLP PIPELINE     │    │     SEARCH BOX 2: LLM SEARCH     │   │
│   │   [AVAILABLE NOW]                │    │     [COMING SOON]                │   │
│   │   • Multiline legal query input  │    │     • Disabled textarea          │   │
│   │   • Curated sample queries       │    │     • Architectural roadmap      │   │
│   │   • Top-K selector (3–15)        │    │     • No fake responses          │   │
│   └──────────────────────────────────┘    └──────────────────────────────────┘   │
│                                                                                  │
│   Search Results (Summary Bar, RRF decomposition, Judgment Cards, Full Text Modal)│
│   • Tab 1: Retrieval Decomposition (BM25 vs. Semantic Rank & %)                  │
│   • Tab 2: LegalNER Entities (8 classes, deduplicated provisions)                │
│   • Tab 3: Rhetorical Role Paragraphs (7 discourse roles with exact offsets)     │
│   • Tab 4: Citation Network (Intra-corpus resolved vs. external precedents)      │
│   • Tab 5: Provenance & Offset Integrity Verification                            │
│   About Section • How It Works (6 Stages) • Technology Deep-Dive • Legal Footer   │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │ HTTP REST / JSON
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                            PYTHON FASTAPI BACKEND                                │
│   app/main.py (Lifespan Singleton Engine, StaticFiles Mount for frontend/dist)   │
│                                                                                  │
│   GET  /api/health               GET  /api/sample-queries                        │
│   POST /api/search               GET  /api/judgment/{case_id}                    │
│   GET  /api/judgment/{case_id}/citations                                         │
└────────────────────────────────────────┬─────────────────────────────────────────┘
                                         │
                                         ▼
┌──────────────────────────────────────────────────────────────────────────────────┐
│                       WORKING LAWLINGO NLP & IR ENGINE                           │
│                                                                                  │
│   ┌────────────────────────┐  ┌────────────────────────┐  ┌────────────────────┐ │
│   │     BM25 RETRIEVER     │  │   SEMANTIC RETRIEVER   │  │ RECIPROCAL RANK    │ │
│   │  (BM25Okapi k1=1.5)    │  │ (MiniLM-L6-v2 384-dim) │  │ FUSION (k=60)      │ │
│   └───────────┬────────────┘  └───────────┬────────────┘  └─────────┬──────────┘ │
│               └─────────────────────┬─────┘                         │            │
│                                     ▼                               ▼            │
│                       ┌───────────────────────────┐   ┌────────────────────────┐ │
│                       │ SearchExplainer           │   │ Preprocessed Corpus    │ │
│                       │ (Mathematical Attrib.)    │   │ 2,488 Judgments        │ │
│                       └─────────────┬─────────────┘   │ 70,711 Passages        │ │
│                                     ▼                 └────────────────────────┘ │
│   ┌────────────────────────┐  ┌────────────────────────┐  ┌────────────────────┐ │
│   │ InLegalBERT LegalNER   │  │ InLegalBERT Rhetorical │  │ Citation Engine    │ │
│   │ (8 BIO Entity Classes) │  │ Roles (7 Discourse)    │  │ (Matcher & Graph)  │ │
│   └────────────────────────┘  └────────────────────────┘  └────────────────────┘ │
└──────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Files Created and Modified

### 3.1 Backend Application (`app/`)
| File | Status | Description |
| :--- | :--- | :--- |
| `app/__init__.py` | Created | Python package marker for application backend. |
| `app/main.py` | Created | Production FastAPI service with lifespan manager, singleton engine initialization, CORS, request/response models, REST endpoints, and static file hosting. |

### 3.2 Frontend Application (`frontend/`)
| File | Status | Description |
| :--- | :--- | :--- |
| `frontend/package.json` | Created | Dependencies (`react`, `react-dom`, `framer-motion`, `lucide-react`, `tailwindcss`, `vite`). |
| `frontend/vite.config.js` | Created | Vite configuration with React plugin and `/api` proxy targeting `http://127.0.0.1:8000`. |
| `frontend/tailwind.config.js` | Created | Courtroom legal theme (Navy `#0B132B`, Dark `#070D1E`, Card `#111C3A`, Gold `#D4AF37`, Ivory `#F8F9FA`). |
| `frontend/postcss.config.js` | Created | PostCSS setup for Tailwind CSS and Autoprefixer. |
| `frontend/index.html` | Created | HTML entrypoint with Cinzel/Inter typography, legal metadata, and favicon. |
| `frontend/src/index.css` | Created | Global styles, glassmorphism utilities, gold text gradients, and scrollbars. |
| `frontend/src/main.jsx` | Created | React 18 DOM mount. |
| `frontend/src/App.jsx` | Created | Root application state, query handler, API integration, and modal management. |
| `frontend/src/components/Navbar.jsx` | Created | Persistent courtroom navigation bar with live corpus status pill. |
| `frontend/src/components/Hero.jsx` | Created | Animated hero with legal illustration, tagline, and two search entry cards. |
| `frontend/src/components/LegalScalesAnimation.jsx` | Created | Framer Motion animated Scales of Justice with balancing beam and courthouse columns. |
| `frontend/src/components/SearchBoxes.jsx` | Created | **Two distinct search boxes**: Box 1 (NLP Pipeline, Available) and Box 2 (LLM Search, Coming Soon). |
| `frontend/src/components/SearchResults.jsx` | Created | Search summary header, query analysis tags, latency metrics, and inter-case citation banner. |
| `frontend/src/components/JudgmentCard.jsx` | Created | Expandable judgment card with component ranks, RRF score, and 5 detailed explainability tabs. |
| `frontend/src/components/EntityBadges.jsx` | Created | LegalNER visualization with deduplicated statutes/sections and 8 grouped entity classes. |
| `frontend/src/components/RhetoricalTabs.jsx` | Created | 7-role discourse view with ratio decidendi excerpt and paragraph offsets. |
| `frontend/src/components/CitationNetwork.jsx` | Created | Intra-corpus resolved precedents vs. external authorities and inter-result cross-citations. |
| `frontend/src/components/JudgmentModal.jsx` | Created | Full-text judgment reading drawer with in-text search filter and copy utilities. |
| `frontend/src/components/AboutSection.jsx` | Created | Non-technical explanation of legal research, stare decisis, and NLP IR assistance. |
| `frontend/src/components/HowItWorks.jsx` | Created | 6-step animated workflow timeline. |
| `frontend/src/components/TechnologySection.jsx` | Created | Technical showcase of BM25, Semantic Embeddings, LegalNER, Rhetorical Roles, and Explainability. |
| `frontend/src/components/Footer.jsx` | Created | Mandatory legal research disclaimer, technology stack credits, and copyright. |

### 3.3 Test Suite & Documentation
| File | Status | Description |
| :--- | :--- | :--- |
| `tests/test_api_integration.py` | Created | 8 integration tests covering health, search, validation, judgment retrieval, citations, and frontend mounting. |
| `README.md` | Modified | Updated with Phase 12 execution, setup instructions, development modes, and API endpoints. |
| `data/reports/phase12/PHASE12_IMPLEMENTATION_REPORT.md` | Created | Comprehensive final Phase 12 architectural report. |

---

## 4. API Endpoints Specification

### 4.1 `GET /api/health`
- **Purpose:** Verifies backend health, corpus chunk count, year coverage, and loaded model architectures.
- **Response Format:**
  ```json
  {
    "status": "healthy",
    "initialized": true,
    "corpus": {
      "jurisdiction": "Supreme Court of India",
      "judgment_count": 2488,
      "chunk_count": 70711,
      "years_covered": [2023, 2024, 2025]
    },
    "models": {
      "legal_ner": "law-ai/InLegalBERT (Token Classification)",
      "rhetorical_roles": "law-ai/InLegalBERT (Sequence Classification)",
      "semantic_retriever": "sentence-transformers/all-MiniLM-L6-v2 (384-dim)",
      "lexical_retriever": "BM25Okapi (k1=1.5, b=0.75)",
      "rank_fusion": "Reciprocal Rank Fusion (k=60)"
    }
  }
  ```

### 4.2 `GET /api/sample-queries`
- **Purpose:** Provides curated legal research queries for instant test execution in the UI.
- **Sample Queries Provided:**
  - *"anticipatory bail and personal liberty under Article 21"*
  - *"Section 498A IPC cruelty and quashing after matrimonial dispute settlement"*
  - *"quashing of criminal proceedings and FIR under Section 482 CrPC"*
  - *"twin conditions for grant of bail under Section 45 of Prevention of Money Laundering Act PMLA"*
  - *"appointment of sole arbitrator under Section 11 of Arbitration and Conciliation Act"*

### 4.3 `POST /api/search`
- **Purpose:** Executes end-to-end hybrid legal search and evidence enrichment.
- **Request Body:**
  ```json
  {
    "query": "anticipatory bail and personal liberty",
    "top_k": 5,
    "mode": "document"
  }
  ```
- **Validation:** Minimum 2 characters, maximum 1,000 characters. Rejects empty whitespace with HTTP 400.
- **Enrichment Returned:**
  - `execution_profile_ms`: Latency breakdown (`retrieval_ms`, `explanation_ms`, `api_total_ms`).
  - `query_analysis`: Extracted statutory sections and statute acronyms.
  - `results`: Ordered array of judgments with `rank`, `document_key`, `case_title`, `metadata`, `retrieval_explanation`, `entity_explanation`, `rhetorical_evidence`, `citation_explanation`, and `provenance`.
  - `inter_case_graph`: Graph nodes and edges between retrieved cases.

### 4.4 `GET /api/judgment/{case_id}`
- **Purpose:** Loads authentic judgment text from `data/processed/preprocessed/{year}/{case_id}_FINAL_PREPROCESSED.txt`.
- **Response Format:** Document key, case name, year, court, citation, bench, word count, character count, and full text.
- **Error Handling:** Returns HTTP 404 if the judgment ID is not found.

### 4.5 `GET /api/judgment/{case_id}/citations`
- **Purpose:** Extracts and resolves precedent citations for an individual judgment.
- **Response Format:** Total citations, intra-corpus resolved citations, external authorities, and directed citation edges.

---

## 5. UI/UX Design & Frontend Features

### 5.1 Courtroom Aesthetic & Theme
The frontend incorporates a sophisticated legal palette:
- **Navy & Charcoal Backgrounds:** Deep midnight blue (`#070D1E`), rich navy (`#0B132B`), and charcoal card surfaces (`#111C3A`).
- **Gold & Brass Accents:** Refined antique gold (`#D4AF37`), warm amber gradients, and subtle gold borders (`border-legal-gold/40`).
- **Ivory & Slate Typography:** Cinzel serif for authoritative courtroom headings; Inter sans-serif for high-legibility legal prose.
- **Visual Legal Motifs:** Courthouse columns, scales of justice balance beam, legal scrolls, and gavel emblems.

### 5.2 Interactive Animations (Framer Motion)
- **Hero Scales of Justice:** Gentle harmonic oscillation of the central balance beam with floating document and precedent book icons.
- **Hover Transitions:** Judgment cards lift subtly with soft gold glow shadows (`shadow-gold-glow`).
- **Staggered Results Rendering:** Retrieved judgments animate smoothly into view upon query completion.
- **Interactive Full-Text Drawer:** Full modal reading interface with smooth entrance/exit scaling and keyword filtering.

### 5.3 The Two Search Boxes
1. **Search Box 1 — NLP Pipeline (`AVAILABLE`):**
   - Active, multiline textarea with responsive focus borders.
   - Quick-chips for curated Indian legal topics.
   - Top-K selector (3, 5, 10, 15).
   - Real-time loading indicator: *"Processing Hybrid Search & Neural Extraction…"*.
2. **Search Box 2 — LLM Search (`COMING SOON`):**
   - Disabled textarea with visible yellow/amber warning badge.
   - Informational card explaining upcoming multi-turn conversational synthesis.
   - Disabled submit button with clear "Unavailable" designation.
   - Strictly zero simulated or fake LLM responses.

---

## 6. Verification and Test Results

### 6.1 Test Suite Summary
| Test Module | Tests | Failures | Errors | Status | Duration |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `tests.test_api_integration` (FastAPI Endpoints) | 8 | 0 | 0 | **PASS** | 15.2s |
| `tests` (Pipeline & Core Unit Tests) | 110 | 0 | 0 | **PASS** | 2.1s |
| `tests.retrieval` (BM25, Semantic, RRF) | 43 | 0 | 0 | **PASS** | 0.8s |
| `tests.intelligence` (Entities, Citations, Graph) | 22 | 0 | 0 | **PASS** | 1.5s |
| `tests.explainability` (Score Attribution, Evidence) | 6 | 0 | 0 | **PASS** | 0.1s |
| **Total Test Suite** | **189** | **0** | **0** | **100% PASS** | **19.7s** |

### 6.2 Frontend Production Build
```
vite v6.4.5 building for production...
✓ 1958 modules transformed.
dist/index.html                   1.30 kB │ gzip:   0.70 kB
dist/assets/index-BP1Q5wj4.css   39.44 kB │ gzip:   7.14 kB
dist/assets/index-CGH5l2eH.js   351.59 kB │ gzip: 106.02 kB
✓ built in 1.05s
```

### 6.3 End-to-End Query Verification
Query tested: `"anticipatory bail and personal liberty"`  
- **Total judgments returned:** 5
- **Top Result:** `2025_INSC_1114` (*Anna Waman Bhalerao v. State of Maharashtra*)
  - Hybrid RRF Score: `0.032787` (BM25 Rank #1, Semantic Rank #1)
  - Extracted Section: `Section 438 of Code of Criminal Procedure, 1973`
  - Provenance: `data/processed/preprocessed/2025/2025_INSC_1114_FINAL_PREPROCESSED.txt` (65,339 characters)
  - Character offsets verified: **YES**

---

## 7. Known Limitations & Roadmap

1. **CPU Neural Latency:**
   - On CPU, sequential InLegalBERT classification across 100+ paragraphs takes ~1.5–2.5 seconds per judgment.
   - *Mitigation implemented:* `SearchExplainer` limits candidate enrichment depth to top-K retrieved cases and uses vector caching.
2. **Gold Annotation Scarcity for Production Corpus:**
   - While the controlled benchmark slice (5 judgments) is verified, the broader 2,488 judgments lack human-annotated entity and rhetorical gold tags.
   - *Mitigation implemented:* UI explicitly displays the legal disclaimer that predicted rhetorical roles and entities are automated navigational aids, not certified facts.
3. **LLM Search Feature:**
   - Generative dialogue search remains in development and is clearly marked as **Coming Soon** without fake or mock APIs.

---

## 8. Setup and Execution Instructions

### Option A: Single-Command Production Server (Recommended)
Run the full-stack application (FastAPI backend + compiled React frontend on port 8000):
```bash
python3 app/main.py
```
Open your browser at: **`http://localhost:8000`**

### Option B: Development Mode (Hot-Reloading)

**Terminal 1 — Backend:**
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```
Swagger API Documentation: **`http://localhost:8000/docs`**

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```
Development Server: **`http://localhost:5173`** (proxies `/api` to port 8000).

---

## 9. Final Sign-Off

The **LawLingo Legal Document Intelligence Framework** web application is fully operational. All requirements outlined in the Phase 12 specification—including the courtroom theme, Framer Motion legal scales animation, educational landing page sections, the two distinct search interfaces, deep hybrid retrieval and neural enrichment, judgment text viewer modal, and REST API integration—are completely fulfilled.

**Sign-off Status: VERIFIED & ACCEPTED**

