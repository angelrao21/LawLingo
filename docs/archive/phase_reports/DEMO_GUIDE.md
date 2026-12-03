# LawLingo: 10-Minute Live Demonstration Guide

## Pre-Demo Launch (30 Seconds Before Presenting)
```bash
cd /Users/angelrao/Desktop/LawLingo
source .venv/bin/activate
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uvicorn app.main:app --host 127.0.0.1 --port 8000
```
Open **`http://127.0.0.1:8000`** in Chrome/Safari (also keep `http://127.0.0.1:8000/docs` ready in a second tab for Swagger API inspection).

---

## Minute-by-Minute Demonstration Script (10 Minutes)

### Minute 0:00 – 1:30 | Overview & Problem Statement (`Overview` Page)
1. Show the **Overview** KPIs: **`2,488` Supreme Court judgments**, **`70,711` chunks**, LegalNER Micro-F1 (`62.01%`), Rhetorical Role Accuracy (`67.16%`), and Reranker AUC (`0.8000`).
2. Point out the **Judgments-by-Year (`2023–2025`)** Recharts bar chart and the **LegalEval** dataset split table (`10,384` NER paragraphs, `31,876` RR sentences).
3. Explain the Dual-Pipeline architecture: 7 LLM-free NLP methods vs. an independent 3-stage Gemini pipeline with anti-hallucination validation.

### Minute 1:30 – 4:00 | Precedent Search & Side-by-Side Comparison (`Precedent Search` Page)
1. Click a **Sample Legal Query** (e.g., *NDPS bail / Section 37* or *Section 482 CrPC quashing*).
2. Run **NLP Mode** with **`RR + Entity Hybrid (Tuned)`**:
   - Highlight the sub-second latency (`~220–614 ms`), `REASONING` / `ISSUES` rhetorical badges on supporting passages, page numbers, matched statutes, and verified citations.
3. Set the **`query_date` filter** to `2023-12-31` and re-run to demonstrate **zero future-case leakage** (all returned cases are from `2023`).
4. Switch to **Side-by-Side Comparison Mode** (`/api/compare`):
   - Show NLP vs. 3-Stage LLM results side-by-side, pointing out **Jaccard overlap**, **latency comparison**, and the explicit **`Live LLM` / `Offline Fallback`** status badge.

### Minute 4:00 – 6:00 | PyMuPDF PDF Upload & Document Intelligence (`Document Intelligence` Page)
1. Click the 1-click authentic judgment demo **`2023_INSC_1004.pdf`** (or upload any `.pdf` judgment).
2. Walk through the live PyMuPDF output:
   - **Page-by-page viewer** with extracted text.
   - **Color-coded Rhetorical Roles** (`FACTS`, `ISSUES`, `ARGUMENTS`, `REASONING`, `DECISION`, `PROCEDURAL`).
   - **8-class LegalNER entity badges** (`STATUTE`, `SECTION`, `PERSON`, `COURT`, `DATE`, etc.).
   - **Deterministic Extractive Summary**, **Legal Relation Triples**, and **Verified Citations**.

### Minute 6:00 – 7:15 | Interactive NLP Pipeline (`NLP Laboratory` Page)
1. Run analysis on a sample legal sentence (e.g., *"The appellant filed a petition under Section 482 CrPC before the Supreme Court on 12 January 2023."*).
2. Show **`legal_tokenize()`** preserving `section_482` alongside `spaCy` **lemmatization, POS tags, and dependency relations**, plus the **Rhetorical Role probability bar chart** and **384-d SBERT embedding** visualization.

### Minute 7:15 – 8:30 | Genuine Model Training (`Model Training` Page)
1. Show the honest backbone disclosure (`all-MiniLM-L6-v2` locally vs. `notebooks/train_inlegalbert_colab.ipynb` for 110M `law-ai/InLegalBERT`).
2. Highlight the **epoch-wise train/validation loss curves**, **classical baselines vs. transformer comparison** (`67.16%` vs. `64.36%` NB / `63.46%` LR), and the **interactive confusion matrix**.

### Minute 8:30 – 9:30 | Research Innovation & Evaluation (`Research & Evaluation` Page)
1. Present the **Phase 7 Validation-Only Tuning Finding**: zeroing out raw entity over-boosting (`alpha_entity=0.0`) raised validation `NDCG@5` from `0.1861` to `0.2490` and achieved top held-out test `MRR` (`0.2444`) and `NDCG@10` (`0.2170`).
2. Show the **Mode-Separated Gemini Table** (`live_llm` `N=2` vs. `offline_fallback` `N=8` due to the 20/day free-tier quota) and explain incomplete relevance judgments transparently.

### Minute 9:30 – 10:00 | Citation Network & Case Explorer (`Citation Network` & `Case Explorer` Pages)
1. Open **Citation Network**, click a node to re-center the directed citation graph, and jump directly to the judgment in **Case Explorer** (`2,488` searchable cases).
2. Conclude with Q&A.
