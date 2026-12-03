# LawLingo: Academic Project Report

**Project Title:** LawLingo — Explainable Dual-Pipeline Legal NLP & Precedent Retrieval for Indian Supreme Court Judgments  
**Date:** November 26, 2026  

---

## 1. Abstract

Legal practitioners and researchers analyzing Indian Supreme Court judgments face severe information overload due to lengthy, unstructured PDF decisions averaging thousands of words. **LawLingo** addresses this challenge by building a reproducible, end-to-end Legal Natural Language Processing (NLP) and Information Retrieval (IR) platform over **2,488 Supreme Court of India judgments (`2023–2025`, `70,711` chunks)**.

The system integrates:
1. **Domain-Adapted Document Intelligence:** Fine-tuned transformer models (`sentence-transformers/all-MiniLM-L6-v2` locally, with a Colab GPU pipeline for 110M-parameter `law-ai/InLegalBERT`) trained on **SemEval 2023 Task 6 / OpenNyAI LegalEval** benchmarks for 8-class Legal Named Entity Recognition (**`0.6201` Micro-F1**) and 7-class Rhetorical Role Classification (**`67.16%` Accuracy / `0.6460` Macro-F1**).
2. **Dual-Method Precedent Retrieval:** Seven deterministic, LLM-free NLP retrieval methods (BoW, TF-IDF, BM25 with `legal_tokenize`, SBERT, Reciprocal Rank Fusion, a query-disjoint Supervised Logistic Regression Reranker achieving `0.8000` test AUC, and a proposed **Rhetorical-Role-Aware Hybrid Retriever**) contrasted against an **independent 3-stage Gemini LLM pipeline** (`gemini-3-flash-preview`) guarded by strict corpus citation validation (`1.0000` validity) and temporal filtering (`0` future-case leaks).
3. **Validation-Tuned Research Finding:** Tuning our proposed hybrid retriever exclusively on a query-disjoint validation split (`10` queries, `49` pairs) revealed that zeroing out raw statutory keyword over-boosting (`alpha_entity=0.0`) while retaining rhetorical-role passage weighting (`ISSUES=1.35`, `REASONING=1.30`, `DECISION=1.20`, `FACTS=1.10`, `PROCEDURAL=0.65`) improves validation `NDCG@5` from `0.1861` to `0.2490` and yields the highest held-out test `MRR` (`0.2444`), `MAP` (`0.1615`), and `NDCG@10` (`0.2170`) among all evaluated NLP methods.

---

## 2. Problem Statement

General-purpose search engines and generative AI chatbots suffer from three major failures in legal precedent retrieval:
1. **Terminological & Structural Mismatch:** Standard tokenizers break statutory references (`Section 498A IPC`, `Article 21`, `2023 INSC 30`), and standard retrievers treat procedural boilerplate identically to ratio decidendi (`REASONING`).
2. **Hallucinated Citations & Temporal Leakage:** Unconstrained LLMs frequently invent non-existent case citations or retrieve judgments decided *after* the query case's filing/decision date.
3. **Opaque Ranking:** Lawyers require supporting passages, page numbers, matched legal issues, and verified citations rather than ungrounded black-box scores.

---

## 3. Objectives

1. Construct a clean, deduplicated, page-referenced Indian Supreme Court corpus (`2023–2025`) with strict train/validation/test isolation.
2. Train and benchmark classical ML and transformer models for Legal NER and Rhetorical Role segmentation on authentic human-annotated benchmarks.
3. Implement and evaluate seven LLM-free NLP precedent retrieval methods alongside an independent 3-stage LLM retrieval pipeline under identical query-disjoint held-out test conditions.
4. Prevent citation hallucination and future-case temporal leakage across both pipelines.
5. Deliver a production-ready FastAPI + React analytics dashboard for interactive search, PyMuPDF document intelligence, and transparent evaluation.

---

## 4. Literature Review (Contextual Positioning)

- **Lexical vs. Dense Legal Retrieval:** Classical lexical models such as TF-IDF and BM25 (Robertson & Zaragoza, 2009) excel at exact statutory matching (`Section 482 CrPC`), whereas dense bi-encoders such as Sentence-BERT (Reimers & Gurevych, 2019) capture doctrinal paraphrases. Reciprocal Rank Fusion (Cormack et al., 2009) combines both without score calibration.
- **Indian Legal NLP Benchmarks:** Kalamkar et al. (2022) and SemEval 2023 Task 6 (OpenNyAI LegalEval) established standardized Indian court benchmarks for Legal Named Entity Recognition (Task 6B) and Rhetorical Role segmentation (Task 6A), alongside domain-pretrained transformers such as `InLegalBERT` (Paul et al., 2023).
- **Rhetorical-Role-Weighted Retrieval:** Prior legal IR work shows that weighting `RATIO`/`REASONING` and `ISSUES` above `PREAMBLE`/`PROCEDURAL` boilerplate improves precedent relevance—a hypothesis directly tested and validated in Phase 7 of LawLingo.

---

## 5. Dataset Provenance

| Dataset | Source & License | Scale & Splits | Purpose |
| :--- | :--- | :--- | :--- |
| **SC Judgments Corpus** | AWS Open Data (`s3://indian-supreme-court-judgments/`, `2023–2025`) | `2,488` unique judgments, `70,711` chunks (`legal_chunks.parquet`, `source_lookup.parquet`) | Precedent retrieval corpus & citation network |
| **LegalNER** | SemEval 2023 Task 6B / OpenNyAI (`CC-BY-4.0 / Apache-2.0`) | `10,384` paragraphs (`8,041` train / `1,394` val / `949` test across `5,343` IndianKanoon docs; `19,361` entities) | 8-class Legal Named Entity Recognition |
| **Rhetorical Roles** | SemEval 2023 Task 6A / OpenNyAI (`CC-BY-4.0`) | `31,876` sentences across `274` judgments (`25,418` train / `3,568` val / `2,890` test) | 7-class Rhetorical Role segmentation |
| **Precedent Benchmark** | Curated SC legal query-judgment pairs (`ground_truth_testset_50queries.csv`) | `50` queries, `174` graded pairs (Phase 7 disjoint split: `30` train / `10` val / `10` test queries) | Retrieval benchmarking & supervised reranking |

---

## 6. Methodology

### 6.1 Preprocessing & Legal Tokenization
PDF judgments are extracted page-by-page using PyMuPDF, cleaned, chunked into `70,711` overlapping passages with page provenance, and tokenized via `legal_tokenize()` (`src/retrieval/bm25_retriever.py`), which preserves compound legal tokens (`section_498a`, `article_21`, `order_vii`, `2023_insc_30`) while emitting component sub-tokens.

### 6.2 Model Training (Document Intelligence)
- **LegalNER:** `AutoModelForTokenClassification` (`all-MiniLM-L6-v2` locally; `law-ai/InLegalBERT` notebook for Colab GPU), BIO tagging via `convert_spans_to_bio`, `sqrt` class weighting, `lr=5e-5`, `batch_size=32`, 3 epochs.
- **Rhetorical Roles:** Classical baselines (`TF-IDF + Logistic Regression`, `TF-IDF + Multinomial Naive Bayes`) trained on `28,986` sentences; transformer sequence classifier (`all-MiniLM-L6-v2`, `lr=3e-5`, `max_length=128`, 8,000-sentence local subset, 3 epochs).

### 6.3 Dual-Method Precedent Retrieval
1. **NLP Pipeline (`src/retrieval/`):** Implements 7 LLM-free methods: (1) BoW, (2) TF-IDF, (3) BM25, (4) SBERT, (5) BM25+SBERT+RRF, (6) Supervised `StandardScaler + LogisticRegression` Reranker (`7` features), and (7) **RR + Entity Hybrid** (`entity_rr_hybrid_retriever.py`).
2. **Independent LLM Pipeline (`src/llm/`):**
   - *Stage 1:* Gemini (`gemini-3-flash-preview`) extracts structured `facts`, `legal_issues`, `statutes`, and contextual `search_queries`.
   - *Stage 2:* Discovers corpus candidates and validates every `document_key` and citation against `source_lookup.parquet` (`CorpusValidator`), enforcing `decision_date <= query_date`.
   - *Stage 3:* Gemini scores (`0.0–10.0`) and reranks validated candidates with `relevance_reasoning`.

---

## 7. Research Innovation & Ablation Study

Our proposed innovation (`RR + Entity Hybrid`) augments RRF with Rhetorical Role passage weights (`ISSUES=1.35`, `REASONING=1.30`, `DECISION=1.20`, `FACTS=1.10`, `PROCEDURAL=0.65`) and optional statutory/entity overlap bonuses (`alpha_entity`, `beta_semantic`).

- **Validation-Only Grid Search (`10` val queries, `49` pairs):** Untuned defaults (`alpha=0.012, beta=0.015`) scored `Val NDCG@5 = 0.1861`. Tuning exclusively on validation revealed **`alpha_entity=0.0, beta_semantic=0.0` (`RR-Only`)** as optimal (`Val NDCG@5 = 0.2490`, `Val MRR = 0.3250`, `Val P@5 = 0.2200`).
- **Why Zero Entity-Weight Won:** Uncalibrated statutory keyword bonuses over-promote boilerplate judgments that merely cite high-frequency provisions (`Section 482 CrPC`, `Article 226`), whereas rhetorical-role weighting cleanly elevates `ISSUES` and `REASONING` passages.

---

## 8. Experimental Results

### 8.1 Document Intelligence (Held-Out Test Splits)
- **LegalNER (`949` paragraphs, `1,876` entities):** Heuristic Baseline `0.2395` Micro-F1 vs. Fine-Tuned `all-MiniLM-L6-v2` **`0.6201` Micro-F1 (`0.6254` Macro-F1)**.
- **Rhetorical Roles (`2,890` sentences, `30` unseen judgments):** TF-IDF + Naive Bayes `64.36%` Acc (`0.5184` Macro-F1), TF-IDF + Logistic Regression `63.46%` Acc (`0.6020` Macro-F1), Fine-Tuned `all-MiniLM-L6-v2` **`67.16%` Acc (`0.6460` Macro-F1)**.

### 8.2 Held-Out Precedent Retrieval (`10` Query-Disjoint Test Queries, `top_k=10`, Phase 7 Deduplicated)

| Method | P@5 | R@5 | MRR | MAP | NDCG@5 | NDCG@10 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BoW Baseline | 0.0600 | 0.0500 | 0.0500 | 0.0350 | 0.0491 | 0.0506 | 17.5 |
| 2. TF-IDF Baseline | 0.0800 | 0.1167 | 0.1167 | 0.0619 | 0.1051 | 0.1219 | **16.6** |
| 3. BM25 (`legal_tokenize`) | 0.1000 | 0.1333 | 0.1750 | 0.1095 | 0.1363 | 0.1633 | 215.1 |
| 4. Pretrained SBERT (`MiniLM`) | **0.1400** | **0.1667** | 0.2333 | 0.1444 | **0.1962** | 0.1929 | 82.3 |
| 5. BM25 + SBERT + RRF | **0.1400** | **0.1667** | 0.2367 | 0.1542 | 0.1899 | 0.2116 | 223.1 |
| 6. Supervised LR Reranker | 0.1200 | 0.1583 | 0.2000 | 0.0819 | 0.1610 | 0.1583 | 510.1 |
| **7. RR + Entity Hybrid (Tuned)** | **0.1400** | **0.1667** | **0.2444** | **0.1615** | **0.1962** | **0.2170** | 614.1 |

### 8.3 Live Gemini (`gemini-3-flash-preview`) Comparison
- **Phase 4 Mixed Batch (`10` queries, `20,593` tokens):** `P@5=0.1400`, `MRR=0.2367`, `NDCG@10=0.2022`, `42,167.85 ms` mean latency, **`1.0000` corpus citation validity**, **`0` future-case leaks**.
- **Phase 7 Mode-Separated Telemetry:** `live_llm` (`N=2` queries before hitting the 20/day free-tier quota, `9,556` tokens) achieved `P@5=0.6000`, `MRR=0.6000`, `NDCG@10=0.5197` (`12,592.1 ms`); `offline_fallback` (`N=8` queries) achieved `P@5=0.0250`, `NDCG@10=0.1229`. *(Not directly comparable across subsets because `N=2` and `N=8` cover different queries.)*

---

## 9. Limitations

1. **Local MiniLM Backbone vs. `law-ai/InLegalBERT`:** Local checkpoints used `sentence-transformers/all-MiniLM-L6-v2` (22M params) due to CPU constraints and unauthenticated Hugging Face CDN throttling on the 534 MB `law-ai/InLegalBERT` weights. The Colab GPU notebook (`notebooks/train_inlegalbert_colab.ipynb`) is provided for full 110M-parameter training.
2. **Incomplete Relevance Annotations & Small Test Size:** The 50-query benchmark averages `2.48` known relevant judgments per query across `2,488` cases; unjudged relevant retrievals are treated as non-relevant, bounding absolute `Precision@K` and leaving `10` held-out test queries (`36` pairs).
3. **Gemini Free-Tier Quota:** Google AI Studio's `20 requests/day` cap on `gemini-3-flash` limited Phase 7 live execution to `2` full queries before triggering `429 RESOURCE_EXHAUSTED` and clean `offline_fallback`.
4. **Zero `EVIDENCE` Support in LegalEval:** OpenNyAI's 13-class taxonomy maps `EVIDENCE` into `FAC`/`ANALYSIS`, yielding `0` test support for `EVIDENCE`.

---

## 10. Conclusion

LawLingo demonstrates that domain-aware lexical normalization (`legal_tokenize`), rhetorical-role passage weighting, and strict corpus/temporal validation deliver fast (`~0.2–0.6s`), explainable, hallucination-free precedent retrieval—outperforming uncalibrated keyword heuristics and operating cleanly both with and without live LLM access.
