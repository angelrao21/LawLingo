# LawLingo: Model Training & Evaluation Documentation

This document records the exact datasets, split isolation, architectures, hyperparameters, training/validation loss curves, and held-out test metrics for every trained model in **LawLingo**.

> **Transparent Backbone Disclosure:** Due to local CPU compute limits and unauthenticated Hugging Face Hub CDN throttling on the 534 MB `law-ai/InLegalBERT` binary, local transformer fine-tuning was executed with **`sentence-transformers/all-MiniLM-L6-v2`** (22M parameters, 6 layers, 384-d). A ready-to-run Google Colab T4/A100 GPU notebook ([train_inlegalbert_colab.ipynb](file:///Users/angelrao/Desktop/LawLingo/notebooks/train_inlegalbert_colab.ipynb)) is included for full 110M-parameter `law-ai/InLegalBERT` training. Legacy `models/*_inlegalbert` directories are preserved for backward compatibility alongside canonical `models/*_minilm` aliases and `model_metadata.json`.

---

## 1. Legal Named Entity Recognition (LegalNER)

### 1.1 Dataset & Split Isolation
- **Source:** SemEval 2023 Task 6B / OpenNyAI InLegalNER (`NER_TRAIN_JUDGEMENT.json`, `NER_DEV_JUDGEMENT.json`).
- **Total Scale:** `10,384` paragraphs (`19,361` gold entity spans) across `5,343` unique IndianKanoon source documents.
- **Document-Level Split (`0` document or text overlap):**
  - **Train:** `8,041` paragraphs (`3,978` docs, `14,922` entities)
  - **Validation:** `1,394` paragraphs (`701` docs, `2,563` entities)
  - **Held-Out Test:** `949` paragraphs (`664` docs, `1,876` entities)
- **8 Canonical Classes (mapped from 13 OpenNyAI tags):** `PERSON`, `ORGANIZATION`, `LOCATION`, `COURT`, `STATUTE`, `SECTION`, `CASE_CITATION`, `DATE`.

### 1.2 Architecture & Hyperparameters
- **Script:** [train_inlegalbert_phase2.py](file:///Users/angelrao/Desktop/LawLingo/scripts/train_inlegalbert_phase2.py) (`--task ner`)
- **Architecture:** `AutoModelForTokenClassification` (`sentence-transformers/all-MiniLM-L6-v2`) with BIO tagging (`convert_spans_to_bio`, `199/199` round-trip span verification) and special-token masking (`[CLS]`/`[SEP]`/`PAD`).
- **Hyperparameters:** `epochs=3`, `batch_size=32`, `max_length=256`, `learning_rate=5e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, `seed=42`, `patience=2`, `use_class_weights=True` (`sqrt`).

### 1.3 Epoch-Wise Loss & Validation Curve
| Epoch | Train Loss | Val Loss | Val Precision | Val Recall | Val Micro-F1 | Val Macro-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `1.2411` | `0.3848` | `0.4477` | `0.7359` | `0.5567` | `0.5377` |
| 2 | `0.3432` | `0.2609` | `0.5607` | `0.7952` | `0.6576` | `0.6512` |
| **3 (Best)** | **`0.2482`** | **`0.2513`** | **`0.5746`** | **`0.8010`** | **`0.6692`** | **`0.6588`** |

### 1.4 Held-Out Test Evaluation (`949` Paragraphs, `1,876` Entities)
- **Heuristic LegalNER Baseline:** Precision `0.6548`, Recall `0.1466`, Micro-F1 **`0.2395`**, Macro-F1 `0.1625`.
- **Fine-Tuned `all-MiniLM-L6-v2`:** Precision `0.5161`, Recall `0.7767`, Micro-F1 **`0.6201`**, Macro-F1 **`0.6254`** (`1,457` TP / `2,823` predicted).
- **Per-Class Test F1:** `DATE` (`0.8317`, sup `222`), `PERSON` (`0.7813`, sup `356`), `COURT` (`0.7136`, sup `178`), `STATUTE` (`0.7102`, sup `222`), `SECTION` (`0.6987`, sup `258`), `LOCATION` (`0.5538`, sup `183`), `CASE_CITATION` (`0.4138`, sup `298`), `ORGANIZATION` (`0.3000`, sup `159`).

---

## 2. Rhetorical Role Classification

### 2.1 Dataset & Split Isolation
- **Source:** SemEval 2023 Task 6A / OpenNyAI InRhetoricalRoles (`train.json`, `dev.json`).
- **Total Scale:** `31,876` sentences across `274` Indian court judgments.
- **Judgment-Level Split:**
  - **Train:** `25,418` sentences (`208` judgments) *(local transformer trained on `8,000`-sentence subset; classical baselines trained on full `28,986` train+val sentences)*
  - **Validation:** `3,568` sentences (`36` judgments)
  - **Held-Out Test:** `2,890` sentences (`30` unseen judgments)
- **7 Canonical Classes:** `FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE` (`0` support in LegalEval 13-class mapping), `REASONING`, `DECISION`, `PROCEDURAL`.

### 2.2 Architectures & Hyperparameters
1. **TF-IDF + Multinomial Naive Bayes (`alpha=0.5`)** and **TF-IDF + Logistic Regression (`C=1.0`, `class_weight="balanced"`)** via [train_classical_baselines.py](file:///Users/angelrao/Desktop/LawLingo/scripts/train_classical_baselines.py), saved to `models/baselines/`.
2. **Fine-Tuned Transformer (`all-MiniLM-L6-v2`):** `epochs=3`, `batch_size=32`, `max_length=128`, `learning_rate=3e-5`, `weight_decay=0.01`, `warmup_ratio=0.1`, `seed=42`, `use_class_weights=True` (`sqrt`), `max_train_samples=8000`.

### 2.3 Epoch-Wise Loss & Validation Curve (Transformer)
| Epoch | Train Loss | Val Loss | Val Accuracy | Val Macro-F1 | Val Weighted-F1 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | `1.5589` | `1.3112` | `0.6037` | `0.4730` | `0.5610` |
| 2 | `1.1004` | `1.1882` | `0.6284` | `0.5768` | `0.6189` |
| **3 (Best)** | **`0.9212`** | **`1.1465`** | **`0.6385`** | **`0.6523`** | **`0.6345`** |

### 2.4 Held-Out Test Comparison (`2,890` Sentences, `30` Unseen Judgments)
| Model | Accuracy | Macro-F1 (Active) | Weighted-F1 |
| :--- | :---: | :---: | :---: |
| TF-IDF + Multinomial Naive Bayes (`alpha=0.5`) | `0.6436` | `0.5184` | `0.6271` |
| TF-IDF + Logistic Regression (`C=1.0, balanced`) | `0.6346` | `0.6020` | `0.6450` |
| **Fine-Tuned Transformer (`all-MiniLM-L6-v2`)** | **`0.6716`** | **`0.6460`** | **`0.6729`** |

- **Transformer Per-Class Test F1:** `REASONING` (`0.7143`, sup `1241`), `PROCEDURAL` (`0.7131`, sup `817`), `FACTS` (`0.6126`, sup `581`), `DECISION` (`0.5926`, sup `92`), `ISSUES` (`0.5432`, sup `51`), `ARGUMENTS` (`0.3459`, sup `108`).

---

## 3. Supervised Precedent Relevance Reranker

- **Script & Checkpoint:** [train_precedent_reranker.py](file:///Users/angelrao/Desktop/LawLingo/scripts/train_precedent_reranker.py) → `models/reranker/precedent_logreg_reranker.pkl`.
- **Query-Disjoint Splits (`similarity_pairs_expanded.parquet`):** Train `35` queries (`116` pairs), Val `5` queries (`22` pairs), Held-out Test `10` queries (`36` pairs).
- **Model:** `StandardScaler` + `LogisticRegression(class_weight="balanced")`, intercept `+0.9582`.
- **Learned Feature Coefficients:** `lexical_jaccard` (`+1.3966`), `section_overlap` (`+0.7906`), `rrf_score_norm` (`+0.4978`), `bm25_score_norm` (`+0.4316`), `semantic_score` (`+0.2788`), `statute_overlap` (`-0.3594`), `rhetorical_weight` (`0.0`).
- **Pairwise Classification Metrics:** Val `AUC=0.7765` (`Acc=0.8182`, `F1=0.8824`) | Held-out Test `AUC=0.8000` (`Acc=0.6389`, `F1=0.6829`).

---

## 4. Validation-Only Hybrid Weight Tuning (Phase 7)

- **Grid Search Space (on 10 Validation Queries / 49 Pairs ONLY):** `alpha_entity ∈ {0.0, 0.004, 0.008, 0.012, 0.020}` and `beta_semantic ∈ {0.0, 0.005, 0.010, 0.015}`.
- **Result:** Untuned `(0.012, 0.015)` gave `Val NDCG@5 = 0.1861`; optimal **`(0.0, 0.0)` (`RR-Only`)** achieved **`Val NDCG@5 = 0.2490`**, `Val MRR = 0.3250`, `Val P@5 = 0.2200` and highest held-out test `MRR = 0.2444`, `MAP = 0.1615`, `NDCG@10 = 0.2170`.
