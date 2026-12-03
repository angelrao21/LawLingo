# LawLingo: Research Evaluation & Methodology Findings

---

## 1. Matched 8-Query Comparison: Active NLP vs. Live Gemini (`gemini-3-flash-preview`)

Because `2/10` test queries (`Q035`, `Q041`) hit the Google AI Studio `20 requests/day` free-tier cap in Phase 12, below is the **exact matched 8-query comparison (`Q002, Q006, Q007, Q008, Q009, Q015, Q016, Q018`)** on identical query IDs:

| Pipeline | Matched Queries | P@5 | R@5 | MRR | MAP | NDCG@5 | NDCG@10 | Mean Latency (ms) | Tokens |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **NLP: RR + Entity Hybrid (Phase 7)** | 8 | **0.1500** | **0.1458** | **0.1823** | **0.1376** | **0.1419** | **0.1680** | 574.07 | 0 |
| **NLP: Supervised Reranker v2** | 8 | **0.1500** | **0.1458** | 0.1562 | 0.1354 | 0.1371 | 0.1475 | **492.75** | 0 |
| **LLM: Live Gemini (`live_llm`)** | 8 | **0.1500** | **0.1458** | 0.1708 | 0.1177 | 0.1341 | 0.1495 | 15,886.92 | 39,094 |

*(Unmatched `offline_fallback` on `Q035`, `Q041`: `P@5=0.1000`, `NDCG@10=0.4131`, kept strictly separate.)*

---

## 2. Held-Out 10-Query NLP Retrieval Comparison (`NDCG <= 1.0`, Deduplicated)

| Method | P@5 | R@5 | MRR | MAP | NDCG@5 | NDCG@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| BoW Baseline | 0.0600 | 0.0500 | 0.0500 | 0.0350 | 0.0491 | 0.0507 |
| TF-IDF Baseline | 0.0800 | 0.1167 | 0.1167 | 0.0619 | 0.1051 | 0.1219 |
| BM25 (`legal_tokenize`) | 0.1000 | 0.1333 | 0.1750 | 0.1095 | 0.1363 | 0.1633 |
| Pretrained SBERT (`MiniLM`) | **0.1400** | **0.1667** | 0.2333 | 0.1444 | **0.1962** | 0.1929 |
| BM25 + SBERT + RRF (`k=60`) | **0.1400** | **0.1667** | 0.2333 | 0.1611 | **0.1962** | 0.2045 |
| Supervised Reranker v1 (Orig) | 0.1200 | 0.1583 | 0.2000 | 0.0819 | 0.1610 | 0.1583 |
| **Supervised Reranker v2 (Aligned)** | **0.1400** | **0.1667** | 0.2250 | 0.1583 | 0.1923 | **0.2006** |
| **RR + Entity Hybrid (Phase 7 Tuned)** | **0.1400** | **0.1667** | **0.2444** | **0.1615** | **0.1962** | **0.2170** |

---

## 3. Root-Cause Findings & Discrepancy Resolutions

1. **Reranker Discrepancy Fixed (`0.1384` → `0.2006`):** `SupervisedPrecedentReranker.retrieve()` previously ignored `rrf_config` (`k=40, w_bm25=1.2, w_sem=0.8, pool=30`) stored in `phase10_reranker_v2.pkl` and called `HybridRetriever(k=60, pool=60)`. Reading `rrf_config` inside `retrieve()` restored exact **`0.2006` NDCG@10** parity.
2. **Phase 7 Validation-Only Zero Entity-Weight (`alpha_entity=0.0`):** Raw statutory keyword boosting over-promotes boilerplate judgments citing common provisions (`Section 482 CrPC`, `Article 226`); rhetorical-role weighting (`ISSUES 1.35`, `REASONING 1.30`, `PROCEDURAL 0.65`) generalizes better.
3. **False-Negative Contamination in Hard-Negative Mining:** Using top-25 *unjudged* RRF candidates as negatives caused GBDT to drop to `0.0000` because sparse ground truth (`2.48` relevant docs/query) leaves many true positives unjudged. Sampling far-rank negatives (`rank >= 18`) solved this.
4. **Human Verification Queue:** `96` unjudged candidates are exported in [phase10_human_annotation_queue.csv](file:///Users/angelrao/Desktop/LawLingo/data/evaluation/phase10_human_annotation_queue.csv) and graded via [annotate_phase12_queue.py](file:///Users/angelrao/Desktop/LawLingo/scripts/annotate_phase12_queue.py).
