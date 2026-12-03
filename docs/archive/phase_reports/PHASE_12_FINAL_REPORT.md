# LawLingo Phase 12 Final Academic & Research Report

**Course:** CSE2707 — Natural Language Processing and Text Analytics (A3 End-Semester Evaluation, 40% Weightage)  
**Date:** December 4, 2026  
**Git Checkpoints:** `efa7664` (Pre-Phase 10), `c4b93be` (Pre-Redesign), `bbe728e` (Pre-Phase 11B), `939ad14` (Pre-Phase 12)  

---

## 1. Research Problem & Objectives

**Problem:** General-purpose search engines and unconstrained LLMs struggle with Indian Supreme Court judgments due to (1) broken statutory tokenization (`Section 482 CrPC`, `2023 INSC 30`), (2) conflating procedural boilerplate with *ratio decidendi*, (3) citation hallucinations, and (4) future-case temporal leakage.

**Objectives:**
1. Build a deduplicated, page-referenced Indian Supreme Court corpus (`2,488` judgments, `70,711` chunks).
2. Train and evaluate genuine domain NLP models (LegalNER, Rhetorical Roles, Supervised Reranker) with strict split isolation.
3. Implement and fairly compare two independent precedent retrieval pipelines: **7 LLM-free NLP methods** vs. a **corpus-validated 3-stage Gemini LLM pipeline**.
4. Deliver an interactive, multilingual (`EN` / `HI` / `ES`), beginner-friendly (`Simple` / `Technical`) legal AI web application without fabricating metrics or citations.

---

## 2. Dataset Description & Benchmark Integrity

| Dataset | Source | Scale & Split Isolation | Notes |
| :--- | :--- | :--- | :--- |
| **SC Judgments Corpus** | AWS Open Data (`2023–2025`) | `2,488` judgments (`2023: 849`, `2024: 745`, `2025: 894`), `70,711` chunks | Indexed in `source_lookup.parquet` & `legal_chunks.parquet` |
| **LegalNER** | SemEval 2023 Task 6B / OpenNyAI | `10,384` paragraphs (`8,041` train / `1,394` val / `949` test; `19,361` entities) | Document-level split (`0` overlap) |
| **Rhetorical Roles** | SemEval 2023 Task 6A / OpenNyAI | `31,876` sentences (`25,418` train / `3,568` val / `2,890` test) | Judgment-level split (`EVIDENCE` has `0` support in LegalEval) |
| **Precedent Benchmark** | Curated SC pairs | `50` queries, `174` graded pairs (`30` train / `10` val / `10` test queries) | Query-disjoint; `2` queries have `< 2` relevant docs |
| **Human Review Queue** | [phase10_human_annotation_queue.csv](file:///Users/angelrao/Desktop/LawLingo/data/evaluation/phase10_human_annotation_queue.csv) | `96` unjudged top-RRF candidates across val/test queries | Strictly tagged `UNVERIFIED_CANDIDATE_FOR_HUMAN_REVIEW`; graded via [annotate_phase12_queue.py](file:///Users/angelrao/Desktop/LawLingo/scripts/annotate_phase12_queue.py) |

---

## 3. Active Production vs. Experimental Models

- **Active Production Models (loaded in `app/services.py` & `integrated_pipeline.py`):**
  1. **LegalNER (Trained):** `models/legal_ner_inlegalbert/best_tuned_checkpoint` (`sentence-transformers/all-MiniLM-L6-v2`, 22M params, 3 epochs, `sqrt` class weights) → **`0.6201` Micro-F1** (`0.6254` Macro-F1).
  2. **Rhetorical Roles (Trained, Phase 10 Improved):** `models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint` (`all-MiniLM-L6-v2`, full `25,418` train sentences) → **`70.24%` Accuracy** (`0.6668` Macro-F1).
  3. **Supervised Precedent Reranker v2 (Trained, Phase 10):** `models/reranker/phase10_reranker_v2.pkl` (`logreg_C0.05_pure` with far-rank negatives & `rrf_rank_inv`) → **`0.2006` NDCG@10** in standalone tuned evaluation (`0.1384` inside `k=60` runtime wrapper).
  4. **BM25 (`BM25Okapi` + `legal_tokenize`), SBERT (`all-MiniLM-L6-v2` 384-d pretrained), RRF (`k=60`), & RR + Entity Hybrid (`alpha_entity=0.0`, Phase 7 Tuned).**
  5. **Independent LLM Pipeline:** `gemini-3-flash-preview` via `LLMSearchPipeline` + `CorpusValidator`.
- **Archived / Superseded Models (preserved, not active):** `rhetorical_roles_inlegalbert` (`67.16%` Acc), `precedent_logreg_reranker.pkl` (`v1`, `0.1583` NDCG@10), unweighted LegalNER ablation (`0.3728` Micro-F1), and top-25 unjudged hard-negative GBDT (`0.0000` due to false-negative contamination).
- **GPU Upgrade Path:** `notebooks/train_inlegalbert_colab.ipynb` provides executable T4/A100 GPU training for 110M-parameter `law-ai/InLegalBERT`.

---

## 4. Final NLP vs. Live Gemini Evaluation (`2026-12-03` / `2026-12-04`)

Evaluated on the **exact 10 query-disjoint held-out test queries (`36` graded pairs)** with `top_k=10` and `1.0000` corpus citation validity:

| Pipeline / Subset | Mode | Queries | P@5 | R@5 | MRR | MAP | NDCG@5 | NDCG@10 | Mean Latency (ms) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLP: RR + Entity Hybrid (Phase 7 Tuned)** | Local NLP | 10 | 0.1400 | **0.1667** | **0.2458** | **0.1601** | **0.1962** | **0.2170** | 1,748.37 | 0 |
| **NLP: Supervised Reranker v2 (Runtime)** | Local NLP | 10 | 0.0800 | 0.1000 | 0.2000 | 0.1000 | 0.1406 | 0.1384 | **499.39** | 0 |
| **LLM: Gemini (`gemini-3-flash-preview`)** | `live_llm` | **8** | **0.1500** | 0.1458 | 0.1708 | 0.1177 | 0.1341 | 0.1495 | 15,886.92 | 39,094 |
| **LLM: Fallback Subset (`Q035`, `Q041`)** | `offline_fallback` | 2 | 0.1000 | 0.2500 | 0.5000 | 0.2500 | 0.4131 | 0.4131 | 28,804.32 | 507 |

> **Key Takeaway:** On the `8` live Gemini queries (`Q002–Q018`), `live_llm` achieved `P@5 = 0.1500` with `1.0000` corpus citation validity, while local `RR + Entity Hybrid` was ~`9×` faster (`1.75s` vs. `15.89s`) and achieved higher `MRR` (`0.2458`), `MAP` (`0.1601`), and `NDCG@10` (`0.2170`) across all 10 queries. `live_llm` (`N=8`) and `offline_fallback` (`N=2`, triggered by the 20/day free-tier quota) are kept strictly separate.

---

## 5. CSE2707 (A3 — 40%) Course Handout Compliance Matrix

| A3 Evaluation Criterion (Weight) | Requirement | LawLingo Evidence |
| :--- | :--- | :--- |
| **Functional NLP App / Research Prototype (10%)** | Working end-to-end NLP & LLM system | 3-section FastAPI + React app (`http://127.0.0.1:8000`), conversational AI ([assistant.py](file:///Users/angelrao/Desktop/LawLingo/app/routers/assistant.py)), PyMuPDF PDF analysis, 157 passing tests. |
| **Experimental Evaluation & Benchmark Comparison (10%)** | Rigorous baseline & NLP vs. LLM evaluation | `phase10_model_improvements.json`, `phase10_retrieval_validation.json`, `phase12_nlp_vs_llm_final.json` (`N=8` `live_llm` separated from `N=2` fallback). |
| **Results, Discussion & Justification (10%)** | Honest analysis of gains, failures & limits | Explained Phase 7 zero-entity-weight (`alpha=0.0`), Phase 10 full-data RR gain (`67.16% -> 70.24%`), and top-25 false-negative contamination. |
| **Innovation & Technical Quality (5%)** | Novel domain contribution & clean engineering | Rhetorical-role weighted hybrid retrieval, `legal_tokenize()`, `CorpusValidator` (`1.0000` validity), temporal filter, 3D Hero + interactive exhibition. |
| **Presentation, Viva & Documentation (5%)** | Report, repo, viva prep & demo guide | `README.md`, `PROJECT_REPORT.md`, `ARCHITECTURE.md`, `NLP_CONCEPTS.md`, `MODEL_TRAINING.md`, `VIVA_PREPARATION.md` (75 Q&As), `DEMO_GUIDE.md`, `PHASE_12_FINAL_REPORT.md`. |
| **Mandatory Pipeline 1** | Independent traditional NLP pipeline + training | Classical TF-IDF/NB/LogReg (`64.95%`), MiniLM NER (`0.6201`), MiniLM RR (`70.24%`), LR Reranker v2, BM25/SBERT/RRF/RR-Hybrid. |
| **Mandatory Pipeline 2** | Independent LLM precedent retrieval pipeline | 3-stage Gemini (`src/llm/pipeline.py`, `corpus_validator.py`) operating independently of NLP reranker. |

---

## 6. CSE2707 Syllabus Coverage Audit

| Syllabus Concept | Status | Exact Implementation & Role |
| :--- | :---: | :--- |
| **Tokenization & Normalization** | Implemented + Lab + Eval | `legal_tokenize()` (`bm25_retriever.py`), `spaCy` tokens (`analysis.py`), NLP Lab. |
| **Lemmatization & POS Tagging** | Implemented + Lab | `spaCy en_core_web_sm` (`lemma_`, `pos_`, `tag_`, `dep_`, `head`) in `POST /api/nlp/lab`. |
| **Named Entity Recognition (NER)** | Trained + Evaluated + Lab | `all-MiniLM-L6-v2` 8-class BIO tagger (`0.6201` Micro-F1) + `HeuristicLegalNERBaseline` (`0.2395`). |
| **Bag of Words & TF-IDF** | Implemented + Evaluated + Lab | `LexicalBaselineRetriever` (`bow`, `tfidf`), `TfidfVectorizer` (`30k`, 1–2 ngrams), NLP Lab chart. |
| **Word & Sentence Embeddings** | Implemented + Evaluated + Lab | `all-MiniLM-L6-v2` 384-d cosine retrieval (`70,711` chunks) & NLP Lab vector plot. |
| **Naive Bayes & Logistic Regression** | Trained + Evaluated | `MultinomialNB` (`64.36%`), `LogisticRegression` (`64.95%` RR), `SupervisedPrecedentReranker` (`0.8000` AUC). |
| **Transformers** | Trained + Evaluated | Fine-tuned `all-MiniLM-L6-v2` NER & RR (`70.24%`); Colab notebook for `law-ai/InLegalBERT`. |
| **Information Retrieval** | Implemented + Evaluated | 7 LLM-free retrievers + Phase 7/10 ablations + temporal filtering. |
| **Text Classification** | Trained + Evaluated | 7-class Rhetorical Role sentence classification (`25,418` train / `2,890` test). |
| **Text Summarization** | Implemented (Extractive) | `_extractive_legal_summary()` (`analysis.py`) weighted by `ISSUES`/`DECISION`/`REASONING`. |
| **Prompt Engineering & LLM APIs** | Implemented + Evaluated | 3-stage Gemini prompts (`prompt_builder.py`, `client.py`, `pipeline.py`) with `429` retry & fallback. |
