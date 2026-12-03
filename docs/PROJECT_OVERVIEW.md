# LawLingo: Project Overview

**Course:** CSE2707 — Natural Language Processing and Text Analytics (A3 End-Semester Project)  
**Domain:** Indian Supreme Court Precedent Retrieval & Legal Document Intelligence  

## 1. Problem Statement
Legal researchers analyzing Indian Supreme Court judgments face three bottlenecks:
1. Standard tokenizers break statutory citations (`Section 482 CrPC`, `Article 21`, `2023 INSC 30`).
2. Keyword-only search treats procedural boilerplate identically to *ratio decidendi* (`REASONING`).
3. Unconstrained LLMs risk fabricating citations or leaking post-dated precedents.

## 2. Core Capabilities
- **3-Section Editorial Web Experience:** **Home** (scroll-driven 5-chapter story + interactive 3D Scales + Citation Universe), **AI Workspace** (conversational legal assistant with Smart AI / NLP / LLM / Compare modes, PDF upload, and Case/Citation drawers), and **Behind the AI** (live NLP Lab, Training Curves, NLP vs. LLM Arena, and Research Explorer).
- **Dual Independent Retrieval Pipelines:**
  - *NLP Engine (LLM-Free):* BoW, TF-IDF, BM25 (`legal_tokenize`), Pretrained SBERT (`384-d`), RRF (`k=60`), Supervised Reranker v2 (`phase10_reranker_v2.pkl`), and Phase 7 Tuned `RR + Entity Hybrid`.
  - *LLM Engine:* Independent 3-stage Gemini (`gemini-3-flash-preview`) pipeline guarded by `CorpusValidator` (`1.0000` citation validity) and temporal filtering (`decision_date <= query_date`).
- **Multilingual & Accessibility:** English, Hindi (`हिन्दी`), and Spanish (`Español`) UI + query translation, paired with `Simple` and `Technical` explanation modes and `prefers-reduced-motion` support.
