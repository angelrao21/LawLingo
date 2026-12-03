# LawLingo Phase 3 Report: NLP-Based Precedent Retrieval (LLM-Free)

**Date:** 2026-11-25  
**Scope:** Phase 3 — Classical Lexical Baselines, Supervised Precedent Relevance Reranker, Rhetorical-Role & Legal-Entity-Enhanced Hybrid Retrieval, Temporal Leakage Prevention, and Honest Experimental Benchmarking

---

## 1. Key Deliverables & Architecture

All Phase 3 retrieval methods operate **100% deterministically without any LLM or external API calls** over the 70,711-chunk / 2,488-judgment Indian Supreme Court corpus (`2023–2025`):

1. **Preserved Core Retrievers:**
   - [bm25_retriever.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/bm25_retriever.py) (`BM25Okapi` + `legal_tokenize`)
   - [semantic_retriever.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/semantic_retriever.py) (`all-MiniLM-L6-v2` 384-d cosine similarity)
   - [hybrid_retriever.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/hybrid_retriever.py) (Reciprocal Rank Fusion, `k=60`)
2. **BoW & TF-IDF Retrieval Baselines:**
   - [lexical_baselines.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/lexical_baselines.py): `LexicalBaselineRetriever(mode="bow" | "tfidf")` using `legal_tokenize`, L2 normalization, and top-K unique judgment deduplication.
3. **Supervised Precedent Relevance Reranker:**
   - [supervised_reranker.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/supervised_reranker.py) & [train_precedent_reranker.py](file:///Users/angelrao/Desktop/LawLingo/scripts/train_precedent_reranker.py)
   - Trained strictly on the **query-disjoint** `train` (`35` queries, `116` pairs) + `val` (`5` queries, `22` pairs) splits of `data/training/similarity_pairs_expanded.parquet` (`0` overlap with the `10` held-out test queries).
   - Model: `StandardScaler` + `LogisticRegression(class_weight="balanced", C=1.0)` saved to `models/reranker/precedent_logreg_reranker.pkl`.
   - Features & Learned Coefficients: `lexical_jaccard` (`+1.3966`), `section_overlap` (`+0.7906`), `rrf_score_norm` (`+0.4978`), `bm25_score_norm` (`+0.4316`), `semantic_score` (`+0.2788`), `statute_overlap` (`-0.3594`), `rhetorical_weight` (`0.0`).
   - Pairwise Classification Performance: **Val AUC = `0.7765`** (`Acc=0.8182, F1=0.8824`) | **Held-out Test AUC = `0.8000`** (`Acc=0.6389, F1=0.6829`).
4. **Proposed Innovation — Rhetorical-Role-Aware & Legal-Entity-Enhanced Hybrid Retrieval:**
   - [entity_rr_hybrid_retriever.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/entity_rr_hybrid_retriever.py): Prioritizes legally substantive passages (`ISSUES=1.35`, `REASONING=1.30`, `DECISION=1.20`, `FACTS=1.10`) over boilerplate (`PROCEDURAL=0.65`) using our fine-tuned Rhetorical Role classifier, boosts statutory/section overlap (`alpha=0.012`), and rewards multi-passage judgment support (`+0.15 * 2nd_best_passage`).
5. **Temporal Leakage Prevention & Evidence Enrichment:**
   - [temporal_and_enrichment.py](file:///Users/angelrao/Desktop/LawLingo/src/retrieval/temporal_and_enrichment.py): When `query_date` is supplied, future judgments (`decision_date > query_date`) are strictly excluded. Every returned unique judgment includes `score`, `matched_legal_issues`, `matched_statutes`, `matched_sections`, `supporting_passages` (with `page_start`/`page_end` and `rhetorical_role`), and `verified_citations`.
6. **Honest Checkpoint Metadata:**
   - Added `model_metadata.json` and canonical aliases (`models/legal_ner_minilm/best_tuned_checkpoint`, `models/rhetorical_roles_minilm/best_tuned_checkpoint`) clarifying that local checkpoints use `sentence-transformers/all-MiniLM-L6-v2` (384-d, 6 layers) while preserving legacy `*_inlegalbert` paths for backward compatibility.

---

## 2. Experimental Evaluation & Ablation Results

> **Mandatory Disclosure on Evaluation Limitations:**  
> Both benchmarks use **incomplete relevance judgments** over the 2,488-case corpus (average ~`3.5–3.6` judged documents per query). Unjudged retrieved documents are treated as non-relevant, so `Precision@K` is bounded by the number of known relevant judgments per query. Benchmark A evaluates all 7 methods (including the Supervised LR Reranker) on **10 strictly query-disjoint held-out queries** (`36` graded pairs); because `N=10` is small, Benchmark B additionally evaluates all unsupervised methods and innovation ablations on the full **50-query** set (`174` graded pairs).

### 2.1 Benchmark A: 10 Query-Disjoint Held-Out Queries (All 7 Methods + Ablations)

| Method | P@5 | R@5 | P@10 | R@10 | MRR | MAP | NDCG@5 | NDCG@10 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BoW Baseline | 0.0600 | 0.0500 | 0.0400 | 0.0667 | 0.0500 | 0.0350 | 0.0491 | 0.0507 | 16.71 |
| 2. TF-IDF Baseline | 0.0800 | 0.1167 | 0.0600 | 0.1833 | 0.1167 | 0.0619 | 0.1051 | 0.1219 | **14.36** |
| 3. BM25 (`legal_tokenize`) | 0.1000 | 0.1333 | 0.0800 | 0.2167 | 0.1750 | 0.1095 | 0.1363 | 0.1633 | 208.12 |
| 4. Pretrained SBERT (`MiniLM`) | 0.1400 | 0.1667 | 0.0700 | 0.1667 | 0.2333 | 0.1444 | 0.1962 | 0.1929 | 93.57 |
| 5. BM25 + SBERT + RRF | **0.1800** | **0.2667** | 0.1100 | 0.3083 | 0.2367 | 0.2175 | **0.2632** | 0.2849 | 215.35 |
| 6. Supervised LR Reranker | 0.1400 | 0.1583 | **0.1600** | **0.4417** | 0.1750 | **0.2190** | 0.1513 | **0.3084** | 223.26 |
| 7. RR + Entity Hybrid (Full) | 0.1600 | 0.1917 | 0.0900 | 0.2083 | 0.2700 | 0.1693 | 0.2205 | 0.2280 | 223.61 |
| 7a. Ablation: RR-Only Hybrid | 0.1400 | 0.1667 | 0.0900 | 0.2083 | 0.2350 | 0.1608 | 0.1923 | 0.2133 | 220.57 |
| 7b. Ablation: Entity-Only Hybrid | 0.1600 | 0.1917 | 0.0900 | 0.2083 | **0.2750** | 0.1705 | 0.2224 | 0.2299 | 221.26 |

### 2.2 Benchmark B: Full 50 Queries (Unsupervised Methods & Innovation Ablations)

| Method | P@5 | R@5 | MRR | MAP | NDCG@5 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BoW Baseline | 0.0320 | 0.0273 | 0.0550 | 0.0160 | 0.0281 | 15.57 |
| 2. TF-IDF Baseline | 0.0600 | 0.0740 | 0.0938 | 0.0461 | 0.0622 | **14.34** |
| 3. BM25 | 0.0560 | 0.0640 | 0.1148 | 0.0569 | 0.0649 | 211.10 |
| 4. Pretrained SBERT | 0.0560 | 0.0707 | 0.1271 | 0.0691 | 0.0776 | 80.25 |
| 5. BM25 + SBERT + RRF | **0.0840** | 0.1007 | 0.1235 | **0.0912** | 0.1044 | 222.40 |
| 7. RR + Entity Hybrid (Full) | 0.0720 | 0.0857 | **0.1297** | 0.0783 | 0.0934 | 228.90 |
| 7a. Ablation: RR-Only Hybrid | **0.0840** | **0.1073** | 0.1250 | 0.0804 | **0.1050** | 227.40 |
| 7b. Ablation: Entity-Only Hybrid | 0.0720 | 0.0857 | **0.1302** | 0.0783 | 0.0938 | 228.90 |

### 2.3 Honest Scientific Analysis of Findings
1. **Supervised LR Reranker (`@10` Winner):** On Benchmark A, the Logistic Regression reranker achieved the highest **P@10 (`0.1600`)**, **R@10 (`0.4417`)**, **MAP (`0.2190`)**, and **NDCG@10 (`0.3084`)**, confirming that combining lexical Jaccard, section overlap, RRF, BM25, and SBERT improves overall recall/ranking across top-10 candidates, even with only 138 training/validation pairs.
2. **Innovation vs. Ordinary RRF (Mixed / Metric-Specific Gains):**
   - **MRR & Recall@5 / NDCG@5:** `RR + Entity Hybrid (Full)` improved **MRR** over ordinary `BM25 + SBERT + RRF` on both Benchmark A (`0.2700` vs `0.2367`) and Benchmark B (`0.1297` vs `0.1235`), placing the first relevant precedent higher. On Benchmark B, **`RR-Only Hybrid`** achieved the highest **Recall@5 (`0.1073` vs `0.1007`)** and **NDCG@5 (`0.1050` vs `0.1044`)**.
   - **Where Ordinary RRF Still Leads:** Ordinary `BM25 + SBERT + RRF` outperformed `RR + Entity Hybrid (Full)` on `MAP` (`0.0912` vs `0.0783` on 50 queries) and `P@5` (`0.0840` vs `0.0720`). Uncalibrated entity-overlap bonuses (`alpha=0.012`) occasionally over-promoted non-target cases sharing common statutory citations (e.g., `Section 482 CrPC`, `Article 226`).
3. **Temporal Filter Verification:** Querying with `query_date="2023-12-31"` returned 10 judgments, all from `2023` (`future_cases_leaked = 0`, `passed = True`).

---

## 3. Reproducible Commands & Artifacts

- **Benchmark Output:** [phase3_nlp_benchmark.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase3_nlp_benchmark.json)
- **Reranker Checkpoint & Summary:** `models/reranker/precedent_logreg_reranker.pkl`, [reranker_training_summary.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/reranker_training_summary.json)

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/train_precedent_reranker.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/evaluate_phase3_retrieval.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests
```
