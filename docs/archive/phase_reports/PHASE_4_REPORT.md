# LawLingo Phase 4 Report: Independent LLM-Based Precedent Retrieval & Comparison

**Date:** 2026-11-25  
**Scope:** Phase 4 — Live Gemini (`gemini-3-flash-preview`) 3-Stage Precedent Retrieval, Anti-Hallucination Corpus Validation, Temporal Filtering, and Fair NLP vs. Live LLM Benchmark

---

## 1. Architecture & Independence from NLP Pipeline

The LLM precedent retrieval pipeline in [pipeline.py](file:///Users/angelrao/Desktop/LawLingo/src/llm/pipeline.py) (`LLMSearchPipeline.retrieve_precedents`) runs an **independent 3-stage retrieval and reranking pipeline** without using the trained NLP Logistic Regression reranker or the Rhetorical-Role/Entity Hybrid scorer:

1. **Stage 1 — LLM Query & Legal Structure Extraction** ([prompt_builder.py](file:///Users/angelrao/Desktop/LawLingo/src/llm/prompt_builder.py)):
   - Extracts structured JSON (`facts`, `legal_issues`, `statutes`, `search_queries`) from the input query or case description.
2. **Stage 2 — Independent Corpus Discovery & Validation** ([corpus_validator.py](file:///Users/angelrao/Desktop/LawLingo/src/llm/corpus_validator.py)):
   - Discovers candidate judgments across the 2,488-judgment corpus using the LLM-extracted contextual search queries, then validates every candidate against `data/processed/source_lookup.parquet`:
     - Rejects any out-of-corpus or hallucinated `document_key`.
     - Canonicalizes `case_name`, `citation`, `decision_date`, `judgment_year`, `judge`, and `source_pdf_path`.
     - Enforces temporal constraints (`decision_date <= query_date`) to prevent future-case leakage.
3. **Stage 3 — LLM Relevance Assessment & Reranking**:
   - Scores and reranks validated candidates (`0.0–10.0`) with explicit `relevance_reasoning`, rejecting any hallucinated `document_key`s (`hallucinated_keys_rejected`), and returning top-K unique precedents with `supporting_passages` and `source_references`.
4. **Provider & Rate-Limit Resilience** ([client.py](file:///Users/angelrao/Desktop/LawLingo/src/llm/client.py)):
   - Configured `LLM_PROVIDER=gemini` and `LLM_MODEL=gemini-3-flash-preview` via `.env` (gitignored, never hardcoded).
   - Added automatic exponential-backoff retry for `429`/`503` rate-limit responses and explicit `execution_mode` tracking (`"live_llm"` vs `"offline_fallback"`).

---

## 2. Live Gemini Execution & Diagnostics

- **Connectivity Verification (`verify_gemini_connection.py`):** `SUCCESS: Connected to Gemini (gemini-3-flash-preview)` (`GEMINI_LIVE_OK`).
- **Execution Mode Observed During 10-Query Benchmark:** `["live_llm", "offline_fallback"]`
  - Live Gemini calls succeeded across the batch, consuming **`20,593` total tokens** (`gemini-3-flash-preview`), while 5 individual Stage 1/Stage 3 API requests hit the 45s timeout or transient `RemoteDisconnected` and gracefully degraded to `offline_fallback` for those steps rather than crashing.
- **Corpus Citation Validity Rate:** `1.0000` (100% of returned judgments & citations verified against `source_lookup.parquet`)
- **Top-10 Overlap (`Jaccard`) with `RR + Entity Hybrid`:** `0.7909`
- **Temporal Filter Check (`query_date="2023-12-31"`):** Returned 5 judgments, all from `2023` (`future_cases_leaked = 0`, `passed = True`).

---

## 3. Fair Comparison: Independent NLP vs. Live Gemini (`gemini-3-flash-preview`)

Evaluated on the **exact same 10 query-disjoint held-out queries** (`data/evaluation/held_out_test_queries_disjoint.csv`, 36 graded pairs, `top_k=10`). *(Note: Relevance judgments are incomplete across 2,488 cases, and N=10 is a small test sample.)*

| Pipeline / Method | Mode | P@5 | R@5 | P@10 | R@10 | MRR | MAP | NDCG@5 | NDCG@10 | Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| NLP: BM25 + SBERT + RRF | Local NLP | **0.1800** | **0.2667** | 0.1100 | 0.3083 | 0.2367 | 0.2175 | **0.2632** | 0.2849 | 260.59 |
| NLP: Supervised LR Reranker | Local NLP | 0.1400 | 0.1583 | **0.1600** | **0.4417** | 0.1750 | **0.2190** | 0.1513 | **0.3084** | 225.00 |
| NLP: RR + Entity Hybrid | Local NLP | 0.1600 | 0.1917 | 0.0900 | 0.2083 | **0.2700** | 0.1693 | 0.2205 | 0.2280 | **224.07** |
| LLM Pipeline (`gemini-3-flash-preview`) | `live_llm` (+ fallback on timeout) | 0.1400 | 0.1667 | 0.0800 | 0.1917 | 0.2367 | 0.1442 | 0.1899 | 0.2022 | 42,167.85 |

### Key Takeaways
1. **Latency vs. Accuracy Tradeoff:** Local NLP pipelines execute in **224–261 ms/query** (~160× faster than live Gemini API at **42,168 ms/query** including Stage 1+3 calls and transient API timeouts) while achieving higher Precision@5 (`0.1800` vs `0.1400`), Recall@10 (`0.4417` vs `0.1917`), and MAP (`0.2190` vs `0.1442`) on the 10-query benchmark.
2. **Zero Hallucinations & Temporal Safety:** Every returned judgment from the live LLM pipeline passed `CorpusValidator` (`1.0000` citation validity) and `query_date` filtering (`0` future cases leaked).

---

## 4. Reproducible Artifacts & Verification

- **Comparison Report:** [phase4_nlp_vs_llm_comparison.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase4_nlp_vs_llm_comparison.json)
- **Focused Tests:** [test_phase3_and_phase4_pipelines.py](file:///Users/angelrao/Desktop/LawLingo/tests/test_phase3_and_phase4_pipelines.py)

```bash
python3 scripts/verify_gemini_connection.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 scripts/compare_nlp_vs_llm.py
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests
```
