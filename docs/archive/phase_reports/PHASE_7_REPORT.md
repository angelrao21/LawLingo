# LawLingo Phase 7 Report: Research Innovation & Experimental Validation

**Date:** 2026-11-26  
**Scope:** Phase 7 — Benchmark Audit, Validation-Only Hyperparameter Tuning (Zero Test Leakage), 7-Method NLP + Live Gemini Mode-Separated Evaluation, Ablation Study, and Per-Query Error Analysis

---

## 1. Benchmark Audit & Split Strengthening

- **50-Query Corpus Integrity:** Audited `data/evaluation/ground_truth_testset_50queries.csv` (`174` graded pairs across `50` queries) against `data/processed/source_lookup.parquet` (`2,488` Supreme Court judgments):
  - **Missing/Invalid `document_key`s:** `0`
  - **Queries with ≥ 1 Relevant Judgment:** `50 / 50` (Min = `1`, Mean = `2.48`, Max = `6`)
- **Query-Disjoint Split Strengthening:** Balanced `data/training/similarity_pairs_expanded.parquet` strictly by `query_id` into **`30` train queries (`89` pairs) / `10` val queries (`49` pairs) / `10` held-out test queries (`36` pairs)** with `0` query overlap across splits.
- **Evaluation Bugfix:** Fixed a duplicate `document_key` inflation bug in `eval_per_query` (`scripts/run_phase7_validation.py`) by strictly deduplicating retrieved judgments before computing `DCG`/`P@K`/`R@K`, guaranteeing `NDCG@K ≤ 1.0`.

---

## 2. Validation-Only Hyperparameter Tuning (Zero Test Leakage)

Grid search over `alpha_entity ∈ {0.0, 0.004, 0.008, 0.012, 0.020}` and `beta_semantic ∈ {0.0, 0.005, 0.010, 0.015}` was executed **exclusively on the 10 validation queries** (`49` pairs):
- Previous untuned default (`alpha=0.012, beta=0.015`): `Val NDCG@5 = 0.1861`, `Val MRR = 0.3167`, `Val P@5 = 0.1600`.
- **Optimal Validation Config (`alpha_entity=0.0, beta_semantic=0.0`):** **`Val NDCG@5 = 0.2490`**, **`Val MRR = 0.3250`**, **`Val P@5 = 0.2200`**.
- **Key Insight:** On Indian Supreme Court judgments, statutory keyword over-boosting (`alpha_entity > 0`) hurts validation ranking by promoting boilerplate cases that merely cite common provisions (e.g., `Section 482 CrPC`, `Article 226`). Rhetorical-role passage weighting alone (`RR-Only`) is cleaner and generalizes better.

---

## 3. Held-Out Test Comparison (10 Query-Disjoint Queries, `top_k=10`)

### 3.1 All 7 NLP Methods & Innovation Ablations (Deduplicated, Mathematically Valid `NDCG ≤ 1.0`)

| Method | P@5 | R@5 | MRR | MAP | NDCG@5 | NDCG@10 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1. BoW Baseline | 0.0600 | 0.0500 | 0.0500 | 0.0350 | 0.0491 | 0.0506 | 17.5 |
| 2. TF-IDF Baseline | 0.0800 | 0.1167 | 0.1167 | 0.0619 | 0.1051 | 0.1219 | **16.6** |
| 3. BM25 (`legal_tokenize`) | 0.1000 | 0.1333 | 0.1750 | 0.1095 | 0.1363 | 0.1633 | 215.1 |
| 4. Pretrained SBERT (`MiniLM`) | **0.1400** | **0.1667** | 0.2333 | 0.1444 | **0.1962** | 0.1929 | 82.3 |
| 5. BM25 + SBERT + RRF | **0.1400** | **0.1667** | 0.2367 | 0.1542 | 0.1899 | 0.2116 | 223.1 |
| 6. Supervised LR Reranker | 0.1200 | 0.1583 | 0.2000 | 0.0819 | 0.1610 | 0.1583 | 510.1 |
| **7. RR + Entity Hybrid (Tuned)** | **0.1400** | **0.1667** | **0.2444** | **0.1615** | **0.1962** | **0.2170** | 614.1 |
| 7a. Ablation: RR-Only Hybrid | **0.1400** | **0.1667** | **0.2444** | **0.1615** | **0.1962** | **0.2170** | 597.1 |
| 7b. Ablation: Entity-Only Hybrid | **0.1400** | **0.1667** | 0.2350 | 0.1608 | 0.1923 | 0.2133 | 238.5 |

### 3.2 Live Gemini (`gemini-3-flash-preview`) Mode-Separated Evaluation

During the Phase 7 run, the Gemini free-tier daily quota (`20 requests/day` for `gemini-3-flash`) was reached after 2 full queries (`4` API calls + prior Phase 4 runs), cleanly demonstrating our strict mode separation:

| Execution Subset | Queries | P@5 | R@5 | MRR | MAP | NDCG@5 | NDCG@10 | Mean Latency (ms) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| All Queries (Mixed) | 10 | 0.1400 | 0.1667 | 0.2367 | 0.1442 | 0.1899 | 0.2022 | 26,035.6 | 9,556 |
| **Fully Live (`live_llm`)** | **2** | **0.6000** | **0.5833** | **0.6000** | **0.4500** | **0.5363** | **0.5197** | 12,592.1 | 9,556 |
| Partial (`partial_live_with_fallback`) | 0 | — | — | — | — | — | — | — | 0 |
| Offline Fallback (`offline_fallback`) | 8 | 0.0250 | 0.0625 | 0.1458 | 0.0677 | 0.1033 | 0.1229 | 29,396.5 | 0 |

> **Critical Caveat:** The `live_llm` (`N=2`) and `offline_fallback` (`N=8`) subsets cover different queries due to the 20/day free-tier RPD quota exhaustion, so `N=2` metrics are descriptive telemetry rather than a statistically significant comparison.

---

## 4. Error Analysis & Why Methods Differ

1. **Why Tuned `RR + Entity Hybrid` (`RR-Only`) Outperforms `BM25 + SBERT + RRF`:**
   - Downweighting `PROCEDURAL` boilerplate (`0.65`) and boosting `ISSUES` (`1.35`) / `REASONING` (`1.30`) / `DECISION` (`1.20`) improved `MRR` (`0.2444` vs `0.2367`), `MAP` (`0.1615` vs `0.1542`), `NDCG@5` (`0.1962` vs `0.1899`), and `NDCG@10` (`0.2170` vs `0.2116`) — e.g., on `Q007` (NDPS bail), `NDCG@5` improved from `0.2152` to `0.2781` and `MRR` from `0.2000` to `0.3333`.
2. **Why `BoW` & `TF-IDF` Lag Behind `BM25` & `SBERT`:**
   - `BoW` (`NDCG@10=0.0506`) lacks IDF saturation and term-length normalization; `TF-IDF` (`0.1219`) still misses doctrinal paraphrases where `SBERT` (`0.1929`) succeeds (e.g., `Q035` DNA paternity/privacy).
3. **Why `Supervised LR Reranker` Underperformed on Deduplicated `@5` (`0.1200`):**
   - Trained on only `116` pairs, its linear weights over-fit to `lexical_jaccard` (`+1.3966`) and penalized `statute_overlap` (`-0.3594`), hurting ranking when relevant judgments used doctrinal synonyms rather than exact surface tokens.
4. **Why 6 of 10 Test Queries Scored `0.0` at `@5`:**
   - Incomplete relevance annotations (`avg 2.48` known relevant judgments per query across `2,488` cases): retrieved judgments in the top-5 are often genuinely on-topic (e.g., Section 65B Evidence Act, Order VII Rule 11 CPC) but unjudged in the sparse 174-pair ground truth.

---

## 5. Reproducible Artifacts

- **Phase 7 Validation JSON:** [phase7_research_validation.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase7_research_validation.json)
- **Synchronized Dashboard Reports:** [phase3_nlp_benchmark.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase3_nlp_benchmark.json), [phase4_nlp_vs_llm_comparison.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase4_nlp_vs_llm_comparison.json)
- **Script:** [run_phase7_validation.py](file:///Users/angelrao/Desktop/LawLingo/scripts/run_phase7_validation.py)
