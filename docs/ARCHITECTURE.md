# LawLingo System Architecture

This document presents the end-to-end architecture of **LawLingo** across six views: full-stack system architecture, NLP document intelligence pipeline, model training workflow, NLP precedent retrieval, independent 3-stage LLM retrieval, and corpus/database storage.

---

## 1. Overall System Architecture

```mermaid
flowchart TB
    User["Legal Researcher / User Browser"] -->|"HTTP :8000"| React["React + Tailwind + Recharts SPA (frontend/dist)"]
    React -->|"REST JSON / Multipart PDF"| FastAPI["FastAPI Application (app/main.py)"]

    subgraph Backend["FastAPI Routers & Services"]
        FastAPI --> R1["retrieval.py (/api/nlp/search, /api/compare, /api/llm/jobs)"]
        FastAPI --> R2["analysis.py (/api/analyze/pdf, /api/analyze/text, /api/nlp/lab)"]
        FastAPI --> R3["metadata.py (/api/models/metadata, /api/benchmarks, /api/cases, /api/citations/network)"]
        R1 & R2 & R3 --> Engine["BackendEngine (app/services.py)\nTTLCache + ThreadPoolExecutor"]
    end

    Engine --> NLPRet["7 LLM-Free NLP Retrievers\n(src/retrieval/)"]
    Engine --> LLMRet["Independent 3-Stage LLM Pipeline\n(src/llm/)"]
    Engine --> Intel["Legal Intelligence & PyMuPDF\n(src/intelligence/, src/pipeline/)"]
    LLMRet -->|"HTTPS + .env API Key"| Gemini["Google Gemini API\n(gemini-3-flash-preview)"]
    NLPRet & LLMRet & Intel --> Storage[("Parquet Corpus & Indexes\n2,488 Judgments / 70,711 Chunks")]
```

---

## 2. NLP Document Intelligence Pipeline

```mermaid
flowchart LR
    Input["Uploaded PDF / Raw Judgment Text"] --> PyMuPDF["PyMuPDF Page Extraction\n(app/routers/analysis.py)"]
    PyMuPDF --> Para["Paragraph & Sentence Segmentation\n(spaCy en_core_web_sm)"]
    Para --> Tok["legal_tokenize()\n(src/retrieval/bm25_retriever.py)"]
    Para --> NER["LegalNER Model (8 Classes)\n(src/pipeline/ner_inference.py)"]
    Para --> RR["Rhetorical Role Classifier (7 Classes)\n(src/pipeline/rhetorical_inference.py)"]
    Para --> Cit["Citation Extractor & Matcher\n(src/citation/)"]
    NER & RR & Cit --> Sum["Extractive Summarizer & Relation Extractor\n(ISSUES/DECISION/REASONING Priority)"]
    Sum --> Out["Structured JSON: Pages, Entities, Roles, Summary, Relations, Verified Citations"]
```

---

## 3. Model Training & Split Isolation Workflow

```mermaid
flowchart TD
    Raw["OpenNyAI LegalEval Raw JSON\n(NER: 10,384 paras | RR: 31,876 sents)"] --> Prep["prepare_legaleval_datasets.py\nDocument-Level Split Isolation"]
    Prep --> SplitNER["LegalNER Parquet\nTrain: 8,041 | Val: 1,394 | Test: 949"]
    Prep --> SplitRR["Rhetorical Roles Parquet\nTrain: 25,418 | Val: 3,568 | Test: 2,890"]

    SplitNER --> BIO["convert_spans_to_bio()\n8 Canonical Classes"]
    BIO --> TrainNER["train_inlegalbert_phase2.py\nMiniLM-L6-v2 (Local) / InLegalBERT (Colab)"]
    TrainNER --> CkptNER["models/legal_ner_minilm/\n(Test Micro-F1: 0.6201)"]

    SplitRR --> Classical["train_classical_baselines.py\nTF-IDF + LogReg (63.46%) & NB (64.36%)"]
    SplitRR --> TrainRR["train_inlegalbert_phase2.py\nMiniLM-L6-v2 (Test Acc: 67.16%)"]
    Classical & TrainRR --> CkptRR["models/baselines/ & models/rhetorical_roles_minilm/"]

    Pairs["50-Query Pairs (174 pairs)"] --> Disjoint["Query-Disjoint Split\n30 Train / 10 Val / 10 Test"]
    Disjoint --> RerankTrain["train_precedent_reranker.py\nStandardScaler + LogisticRegression"]
    RerankTrain --> CkptRerank["models/reranker/precedent_logreg_reranker.pkl\n(Test AUC: 0.8000)"]
```

---

## 4. LLM-Free NLP Precedent Retrieval Pipeline

```mermaid
flowchart LR
    Q["User Query + Optional query_date"] --> Choice{"Selected NLP Method"}
    Choice -->|"1-2"| Lex["BoW / TF-IDF\n(lexical_baselines.py)"]
    Choice -->|"3"| BM25["BM25Okapi + legal_tokenize\n(bm25_retriever.py)"]
    Choice -->|"4"| SBERT["SBERT 384-d Cosine\n(semantic_retriever.py)"]
    Choice -->|"5"| RRF["BM25 + SBERT + RRF (k=60)\n(hybrid_retriever.py)"]
    Choice -->|"6"| LR["Supervised LR Reranker\n(supervised_reranker.py)"]
    Choice -->|"7"| RREnt["RR + Entity Hybrid (Tuned)\n(entity_rr_hybrid_retriever.py)"]

    RRF --> RREnt
    RREnt --> Weight["Rhetorical Role Passage Weights\nISSUES 1.35 | REASONING 1.30 | PROCEDURAL 0.65"]
    Lex & BM25 & SBERT & RRF & LR & Weight --> Temp["Temporal Filter & Enrichment\n(decision_date <= query_date)\nDeduplicate by document_key"]
    Temp --> Res["Top-K Unique Precedents\n+ Passages, Statutes, Verified Citations"]
```

---

## 5. Independent 3-Stage LLM Retrieval Pipeline

```mermaid
flowchart TD
    Q["Query / Case Facts + query_date"] --> S1["Stage 1: LLM Structure Extraction\n(prompt_builder.py -> Gemini API)\nExtracts facts, issues, statutes, search_queries"]
    S1 -->|"429 / Timeout?"| FB1["Deterministic Keyword Fallback\n(mode = offline_fallback / partial)"]
    S1 -->|"Success"| S2["Stage 2: Corpus Discovery & Validation\n(corpus_validator.py)"]
    FB1 --> S2
    S2 --> Val["Validate every document_key against source_lookup.parquet\nReject hallucinated keys & future dates"]
    Val --> S3["Stage 3: LLM Relevance Scoring & Reranking\n(pipeline.py -> Gemini API)\nScores 0.0-10.0 + relevance_reasoning"]
    S3 -->|"Success"| Final["Top-K Validated Precedents\n(citation_validity = 1.0000)"]
    S3 -->|"429 / Timeout?"| FB3["Deterministic Candidate Ranking Fallback"]
    FB3 --> Final
```

---

## 6. Database & Artifact Storage Workflow

```mermaid
flowchart LR
    S3["AWS Open Data S3\n(2023-2025 SC PDFs & Metadata)"] --> Pre["src/preprocessing/\nPyMuPDF + Chunking"]
    Pre --> Chunks[("data/processed/legal_chunks.parquet\n(70,711 chunks)")]
    Pre --> Lookup[("data/processed/source_lookup.parquet\n(2,488 judgments)")]
    Chunks --> BM25Idx[("data/indexes/bm25/")]
    Chunks --> SemIdx[("data/indexes/semantic/\n(384-d embeddings)")]
    Lookup --> Citations["Intra-Corpus Citation Graph\n(/api/citations/network)"]
    BM25Idx & SemIdx & Lookup --> API["FastAPI BackendEngine\n(TTLCache 300s-600s)"]
```
