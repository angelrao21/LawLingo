# LawLingo: Datasets, Trained Models & Architecture Mapping

> **Honest Backbone Disclosure:** Due to local CPU hardware (`cuda: False`, `mps: False`) and unauthenticated Hugging Face CDN throttling on the 534 MB `law-ai/InLegalBERT` weights, local neural checkpoints were fine-tuned on **`sentence-transformers/all-MiniLM-L6-v2`** (22M parameters, 6 layers, 384-d). An executable T4/A100 GPU notebook ([train_inlegalbert_colab.ipynb](file:///Users/angelrao/Desktop/LawLingo/notebooks/train_inlegalbert_colab.ipynb)) is provided for full 110M-parameter `law-ai/InLegalBERT` training.

---

## 1. Datasets & Split Isolation

| Dataset | Source | Splits & Scale | Isolation |
| :--- | :--- | :--- | :--- |
| **SC Judgments Corpus** | AWS Open Data (`2023–2025`) | `2,488` judgments (`2023: 849`, `2024: 745`, `2025: 894`), `70,711` chunks | `source_lookup.parquet`, `legal_chunks.parquet` |
| **LegalNER** | SemEval 2023 Task 6B / OpenNyAI | `8,041` train / `1,394` val / `949` test paragraphs (`19,361` entities) | Document-level (`0` text overlap) |
| **Rhetorical Roles** | SemEval 2023 Task 6A / OpenNyAI | `25,418` train / `3,568` val / `2,890` test sentences (`274` cases) | Judgment-level (`0` case overlap) |
| **Precedent Benchmark** | Curated SC pairs | `50` queries, `174` pairs (`30` train / `10` val / `10` test queries) | Strictly `query_id`-disjoint |

---

## 2. Active Production Models (`app/services.py` & `integrated_pipeline.py`)

| Component | Checkpoint Path | Backbone / Algorithm | Held-Out Test Performance |
| :--- | :--- | :--- | :--- |
| **LegalNER** | `models/legal_ner_minilm/best_tuned_checkpoint` | `all-MiniLM-L6-v2` (3 epochs, `sqrt` class weights) | **0.6201 Micro-F1** (`0.6254` Macro-F1; Heuristic: `0.2395`) |
| **Rhetorical Roles** | `models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint` | `all-MiniLM-L6-v2` (full `25,418` sentences) | **70.24% Acc** (`0.6668` Macro-F1; Phase 2 8k: `67.16%`) |
| **Classical RR** | `models/baselines/phase10_rr_best_classical.pkl` | `TF-IDF (30k, 1-2 ngrams) + LogReg (C=2.0)` | **64.95% Acc** (`0.6152` Macro-F1; NB: `64.36%`) |
| **Supervised Reranker v2** | `models/reranker/phase10_reranker_v2.pkl` | `StandardScaler + LogReg (C=0.05)` + tuned RRF (`k=40`) | **0.2006 NDCG@10** (`0.2250` MRR; `v1`: `0.1583`) |
| **Primary Hybrid** | `EntityRhetoricalHybridRetriever` | `BM25 + SBERT + RRF (k=60)` + RR weights (`alpha_entity=0.0`) | **0.2170 NDCG@10** (`0.2458` MRR, `0.1601` MAP) |
