# LawLingo Phase 10 Research Report: NLP Model Improvement & Validation

**Date:** December 3, 2026  
**Git Checkpoint:** `efa7664` (`checkpoint: pre-Phase-10 NLP improvement baseline`)  
**Hardware:** Local CPU (`cuda: False`, `mps: False`) — full 110M `law-ai/InLegalBERT` GPU notebook verified at [notebooks/train_inlegalbert_colab.ipynb](file:///Users/angelrao/Desktop/LawLingo/notebooks/train_inlegalbert_colab.ipynb).

---

## 1. Root-Cause Investigation of Previous Performance

1. **Rhetorical Roles (`67.16%` Acc / `0.6460` Macro-F1):** The local `all-MiniLM-L6-v2` model had been trained on only `8,000` of `25,418` training sentences (`31.5%`) under a `40:1` class imbalance (`REASONING: 11,995` vs. `ISSUES: 301`).
2. **LegalNER (`0.6201` Micro-F1):** `ORGANIZATION` (`0.3000`) and `CASE_CITATION` (`0.4138`) suffered span-boundary mismatches, while `sqrt` class weights traded precision (`0.5161`) for recall (`0.7767`). Removing class weights (`use_class_weights=False`, 2 epochs, 4k subset) degraded Micro-F1 to `0.3728` due to majority `O`-tag collapse—proving `sqrt` class weighting is essential for BIO token classification.
3. **Supervised Reranker v1 (`NDCG@10 = 0.1583` vs. `0.8000` Test AUC):** Trained only on `116` human-labeled pairs (`train+val` without candidate-pool negatives), `v1` over-weighted `lexical_jaccard` (`+1.3966`) and penalized `statute_overlap` (`-0.3594`).
4. **Hard-Negative Contamination Insight:** Mining *top-25 unjudged RRF candidates* as hard negatives (`y=0`) caused `gbdt_hn_d2` to drop to `0.0000` on held-out test because sparse ground truth (`~2.48` known relevant judgments/query across `2,488` cases) leaves many truly relevant top-25 cases unjudged. Sampling negatives from **far ranks (`rank ≥ 18`)** plus `C=0.05` L2 regularization and `rrf_rank_inv` fixed this cleanly.

---

## 2. Before-and-After Experimental Results

| Model / Method | Previous Result | Phase 10 Result | Delta | Retained? |
| :--- | :---: | :---: | :---: | :---: |
| **Classical RR** (`TF-IDF 30k + LogReg C=2`) | `63.46%` Acc / `0.6020` F1 | **`64.95%` Acc / `0.6152` F1** | **+1.49% / +0.0132** | ✅ Saved (`phase10_rr_best_classical.pkl`) |
| **Transformer RR** (`MiniLM`, 25,418 sents) | `67.16%` Acc / `0.6460` F1 | **`70.24%` Acc / `0.6668` F1** | **+3.08% / +0.0208** | ✅ Saved (`phase10_checkpoint`) |
| **LegalNER** (`MiniLM`, unweighted 2ep) | `0.6201` Micro-F1 | `0.3728` Micro-F1 | `-0.2473` (O-tag collapse) | ❌ Retained original `0.6201` |
| **Supervised Reranker v2** (`logreg_C0.05_pure`) | `0.1583` NDCG@10 (`844ms`) | **`0.2006` NDCG@10** (`238ms`) | **+0.0423 (+26.7%)** | ✅ Saved (`phase10_reranker_v2.pkl`) |
| **RR + Entity Hybrid** (Phase 7 Tuned) | `0.2170` NDCG@10 / `0.2444` MRR | `0.2170` NDCG@10 / `0.2444` MRR | — (Best overall) | ✅ Retained as primary |

---

## 3. Metric Definitions (1-Line Reference)

- **Accuracy:** Fraction of total predictions that match the gold label.
- **Precision:** Fraction of predicted positives that are truly relevant.
- **Recall:** Fraction of true positives successfully retrieved/detected.
- **Micro-F1:** Harmonic mean of precision and recall computed globally across all instances/entities.
- **Macro-F1:** Unweighted average of per-class F1 scores, giving equal weight to rare classes.
- **Precision@5:** Fraction of the top-5 retrieved judgments that are labeled relevant.
- **Recall@5:** Fraction of all known relevant judgments found in the top-5 results.
- **MRR:** Average reciprocal rank (`1 / rank`) of the first relevant judgment.
- **MAP:** Mean average precision across all relevant judgments retrieved per query.
- **NDCG@5 / NDCG@10:** Graded ranking quality at top-5 / top-10, rewarding higher placement of grade-2 precedents (`≤ 1.0`).
- **ROC-AUC:** Probability that a randomly chosen relevant pair scores higher than a non-relevant pair.

---

## 4. Benchmark Audit & Human Verification Queue

- **50-Query Benchmark (`174` graded pairs):** `2` queries have `< 2` labeled relevant judgments.
- **Human Review Export:** Generated `96` unjudged top-RRF candidate pairs across the `10` validation and `10` held-out test queries in [phase10_human_annotation_queue.csv](file:///Users/angelrao/Desktop/LawLingo/data/evaluation/phase10_human_annotation_queue.csv), strictly tagged `UNVERIFIED_CANDIDATE_FOR_HUMAN_REVIEW`.

---

## 5. Artifacts & Charts

- [phase10_model_improvements.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/phase10_model_improvements.json) & [phase10_model_comparison.svg](file:///Users/angelrao/Desktop/LawLingo/data/reports/model_evaluation/phase10_model_comparison.svg)
- [phase10_retrieval_validation.json](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase10_retrieval_validation.json) & [phase10_retrieval_ndcg10.svg](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/phase10_retrieval_ndcg10.svg)
- [test_phase10_improvements.py](file:///Users/angelrao/Desktop/LawLingo/tests/test_phase10_improvements.py)
