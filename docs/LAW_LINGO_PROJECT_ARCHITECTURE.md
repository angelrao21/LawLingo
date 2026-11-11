# LawLingo — Project Architecture & Data Flow Diagrams

> **Audience:** Software engineers, system architects, and technical reviewers.  
> **Notation:** Standard Mermaid diagrams illustrating component interactions, data lifecycles, and network topologies.

---

## 1. High-Level System Architecture

```mermaid
flowchart TD
    subgraph Client["Presentation Tier (Client Browser)"]
        UI["React 18 + Vite Web Application"]
        UI_Search["Dual Search Interface (NLP Pipeline / LLM Coming Soon)"]
        UI_Cards["Interactive Judgment Cards & Discourse Tabs"]
        UI_Modal["Full Text Modal Reading Drawer"]
    end

    subgraph Server["Application Tier (Python FastAPI Server - Port 8000)"]
        API["FastAPI Application (app/main.py)"]
        Static["StaticFiles Mount (frontend/dist)"]
        Lifespan["Lifespan Singleton Engine Manager"]
        
        subgraph Endpoints["REST Endpoints"]
            EP_Health["GET /api/health"]
            EP_Sample["GET /api/sample-queries"]
            EP_Search["POST /api/search"]
            EP_Judgment["GET /api/judgment/{id}"]
            EP_Citations["GET /api/judgment/{id}/citations"]
        end
    end

    subgraph Engine["Intelligence Tier (LawLingo Core Engine)"]
        Explainer["SearchExplainer (src/explainability)"]
        Hybrid["HybridRetriever (src/retrieval)"]
        BM25["BM25Retriever (BM25Okapi)"]
        Semantic["SemanticRetriever (MiniLM-L6-v2)"]
        RRF["Reciprocal Rank Fusion (k=60)"]
        
        subgraph Neural["Neural Inference Services"]
            NER_Svc["LegalNERInferenceService (InLegalBERT)"]
            RR_Svc["RhetoricalRoleInferenceService (InLegalBERT)"]
        end
        
        subgraph Intel["Relational Intelligence Modules"]
            Ent_Mod["EntityIntelligenceModule"]
            Cit_Mod["CitationIntelligenceModule"]
            Rhet_Mod["RhetoricalIntelligenceModule"]
            Graph["LegalCaseGraph"]
        end
    end

    subgraph Storage["Storage Tier (Disk Parquet & Model Checkpoints)"]
        Idx_BM25[("BM25 Index (bm25_model.pkl)")]
        Idx_Sem[("Semantic Vectors (chunk_embeddings.npy)")]
        Chunks[("Legal Chunks (legal_chunks.parquet)")]
        Lookup[("Source Lookup (source_lookup.parquet)")]
        Preproc[("Preprocessed Judgments (2,488 text files)")]
        CKPT_NER[("LegalNER Checkpoint (model.safetensors)")]
        CKPT_RR[("Rhetorical Checkpoint (model.safetensors)")]
    end

    UI -->|HTTP Requests| API
    API --> Endpoints
    API --> Static
    Lifespan --> Explainer
    
    EP_Search --> Explainer
    EP_Judgment --> Preproc
    EP_Citations --> Cit_Mod
    
    Explainer --> Hybrid
    Hybrid --> BM25
    Hybrid --> Semantic
    BM25 --> Idx_BM25
    Semantic --> Idx_Sem
    BM25 --> RRF
    Semantic --> RRF
    
    Explainer --> Neural
    Explainer --> Intel
    NER_Svc --> CKPT_NER
    RR_Svc --> CKPT_RR
    Cit_Mod --> Lookup
    Intel --> Preproc
```

---

## 2. Offline Data Preparation & Indexing Pipeline

```mermaid
flowchart LR
    subgraph RawData["Raw Data Tier"]
        PDFs["2,488 Supreme Court PDFs (data/raw/)"]
        Meta["AWS Open Data Parquet (metadata_2023_2025.parquet)"]
    end

    subgraph Extraction["Text Extraction & Cleaning"]
        PyMuPDF["extract_pdf_text() (PyMuPDF)"]
        Cleaning["clean_discourse_text() (Page Banners Stripped)"]
        TextFiles["2,488 Clean Texts (data/processed/preprocessed/)"]
    end

    subgraph Chunking["Chunking Engine"]
        Sliding["Sliding Window Tokenizer (512 tokens, 64 overlap)"]
        ParquetChunks["70,711 Legal Chunks (legal_chunks.parquet)"]
    end

    subgraph Indexing["Dual Indexing Engine"]
        BuildBM25["build_bm25_index.py (Legal Tokenization)"]
        BuildSem["build_semantic_index.py (MiniLM-L6-v2)"]
        BM25_Out[("bm25_model.pkl (112 MB)")]
        Sem_Out[("chunk_embeddings.npy (108 MB)")]
        Lookup_Out[("source_lookup.parquet (274 KB)")]
    end

    PDFs --> PyMuPDF
    PyMuPDF --> Cleaning
    Cleaning --> TextFiles
    TextFiles --> Sliding
    Sliding --> ParquetChunks
    
    ParquetChunks --> BuildBM25
    ParquetChunks --> BuildSem
    Meta --> Lookup_Out
    
    BuildBM25 --> BM25_Out
    BuildSem --> Sem_Out
```

---

## 3. Query Execution & Explainable Fusion Sequence Diagram

```mermaid
sequenceDiagram
    autonumber
    actor User as User / Researcher
    participant Frontend as React Web Client
    participant FastAPI as FastAPI Backend (app/main.py)
    participant Explainer as SearchExplainer (src/explainability)
    participant Hybrid as HybridRetriever (src/retrieval)
    participant BM25 as BM25Retriever (Inverted Index)
    participant Sem as SemanticRetriever (MiniLM-L6-v2)
    participant Intel as LegalIntelligenceService (src/intelligence)
    participant Disk as Judgment Disk Storage (preprocessed/)

    User->>Frontend: Enters query & clicks "Find Relevant Judgments"
    Frontend->>FastAPI: POST /api/search {"query": "...", "top_k": 5}
    FastAPI->>Explainer: explain_search(query, top_k=5)
    
    par Dual Parallel Candidate Retrieval
        Explainer->>Hybrid: retrieve(query, top_k=5)
        Hybrid->>BM25: retrieve(query, depth=50)
        BM25-->>Hybrid: Top 50 BM25 ranked chunks
    and
        Hybrid->>Sem: retrieve(query, depth=50)
        Sem-->>Hybrid: Top 50 Semantic ranked chunks
    end
    
    Hybrid->>Hybrid: reciprocal_rank_fusion(k=60) + document max-pooling
    Hybrid-->>Explainer: Top 5 diversified judgments
    
    loop For Each Top Candidate Judgment
        Explainer->>Disk: load_judgment_text(document_key)
        Disk-->>Explainer: Authentic judgment prose
        Explainer->>Intel: analyze_judgment(document_key, text)
        par Deep Intelligence Extraction
            Intel->>Intel: Extract & deduplicate statutory provisions
            Intel->>Intel: Run InLegalBERT LegalNER & Rhetorical Roles
            Intel->>Intel: Resolve citations against source_lookup
        end
        Intel-->>Explainer: Structured intelligence bundle
        Explainer->>Explainer: Compute RRF math decomposition & verify offsets
    end
    
    Explainer->>Explainer: Build inter-case citation graph
    Explainer-->>FastAPI: ExplainableSearchResponse object
    FastAPI-->>Frontend: JSON payload (HTTP 200)
    Frontend-->>User: Staggered animation of interactive judgment cards
```

---

## 4. Class & Module Dependency Relationship Diagram

```mermaid
classDiagram
    class SearchExplainer {
        +LegalIntelligenceService service
        +HybridRetriever retriever
        +analyze_query(query)
        +compute_retrieval_explanation()
        +extract_matching_entities()
        +extract_rhetorical_evidence()
        +extract_citation_explanation()
        +explain_search(query, top_k)
    }

    class HybridRetriever {
        +BM25Retriever bm25_retriever
        +SemanticRetriever semantic_retriever
        +DataFrame source_lookup
        +retrieve(query, top_k, mode)
        +reciprocal_rank_fusion()
    }

    class BM25Retriever {
        +BM25Okapi model
        +DataFrame chunk_catalog
        +retrieve(query, top_k)
    }

    class SemanticRetriever {
        +SentenceTransformer model
        +ndarray embeddings
        +retrieve(query, top_k)
    }

    class LegalIntelligenceService {
        +LawLingoPipeline pipeline
        +EntityIntelligenceModule entity_module
        +CitationIntelligenceModule citation_module
        +RhetoricalIntelligenceModule rhetorical_module
        +load_judgment_text(document_key)
        +analyze_judgment(document_key)
    }

    class LawLingoPipeline {
        +LegalNERInferenceService ner_service
        +RhetoricalRoleInferenceService rhetorical_service
        +LegalCitationExtractor citation_extractor
        +segment_paragraphs(text)
        +analyze_text(text)
    }

    SearchExplainer --> HybridRetriever : uses for retrieval
    SearchExplainer --> LegalIntelligenceService : uses for enrichment
    HybridRetriever --> BM25Retriever : lexical search
    HybridRetriever --> SemanticRetriever : vector search
    LegalIntelligenceService --> LawLingoPipeline : neural inference
```

