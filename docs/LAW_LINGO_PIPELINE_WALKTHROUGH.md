# LawLingo — End-to-End Pipeline Walkthrough Guide

> **Audience:** Anyone seeking an exhaustive, step-by-step trace of every single data transformation in LawLingo.  
> **Structure:** Every stage covers: 1) What happens, 2) Why we need it, 3) Input, 4) Output, 5) File path, 6) Function/Class, 7) Library/Model/Algorithm, 8) Everyday analogy, 9) Real LawLingo example, 10) Failure consequence, and implementation status.

---

## Complete Pipeline Flow Diagram

```
[USER QUERY] / [RAW PDF]
      │
      ▼
1. PDF Text Extraction (PyMuPDF) ──────────────► [Raw Text with Page Banners]
      │
      ▼
2. Text Cleaning & Artifact Stripping ─────────► [Clean Legal Text]
      │
      ▼
3. Unicode & Case Normalization ──────────────► [Normalized Text]
      │
      ▼
4. Sentence & Paragraph Segmentation ──────────► [List of Segments with Offsets]
      │
      ▼
5. Legal Tokenization (Regex Word-Boundaries) ──► [Legal Word Tokens]
      │
      ▼
6. Lemmatization Audit [INTENTIONALLY BYPASSED FOR LEGAL INTEGRITY]
      │
      ▼
7. Legal NLP Pre-Processing & Query Analysis ──► [Query Keywords & Sections]
      │
      ▼
8. Chunking (512 tokens, 64 overlap) ──────────► [70,711 Chunks in Parquet]
      │
      ├───────────────────────────────┬──────────────────────────────┐
      ▼                               ▼                              ▼
9. BM25 Indexing               10. Dense Embedding             11. Metadata Lookup
   (BM25Okapi inverted index)     (all-MiniLM-L6-v2)             (source_lookup)
      │                               │                              │
      ├───────────────────────────────┘                              │
      ▼                                                              │
12. Dual Parallel Retrieval:                                         │
    • BM25 Lexical Ranking (Top 50)                                  │
    • Semantic Cosine Ranking (Top 50)                               │
      │                                                              │
      ▼                                                              │
13. Reciprocal Rank Fusion (RRF k=60) ───────────────────────────────┤
      │                                                              │
      ▼                                                              │
14. Diversified Top-K Case Selection ◄───────────────────────────────┘
      │
      ├───────────────────────────────┬──────────────────────────────┐
      ▼                               ▼                              ▼
15. InLegalBERT LegalNER       16. InLegalBERT RR            17. Citation Intelligence
    (8 Entity Classes)             (7 Discourse Roles)           (Matcher & Precedent Graph)
      │                               │                              │
      └───────────────────────────────┼──────────────────────────────┘
                                      ▼
                        18. SearchExplainer Assembly
                            (RRF attribution, verified offsets)
                                      │
                                      ▼
                        19. FastAPI JSON Serialization
                                      │
                                      ▼
                        20. React.js Animated Judgment Cards
```

---

## Stage-by-Stage Technical Walkthrough

---

### Stage 1: PDF Text Extraction
1. **What happens?** Reads binary court judgment PDF files page-by-page and extracts all readable characters while preserving page boundaries.
2. **Why do we need it?** Indian courts publish judgments as raw PDF documents, which cannot be searched directly by NLP models.
3. **Input:** File path to raw `.pdf` (e.g., `data/raw/judgments/2025/2025_INSC_147.pdf`).
4. **Output:** Raw string with `===== PAGE N =====` markers and dictionary of extraction statistics.
5. **File:** `src/preprocessing/extract_text.py`.
6. **Function/Class:** `extract_pdf_text(pdf_path, output_txt_path)`.
7. **Library / Algorithm:** `PyMuPDF` (`fitz` engine).
8. **Analogy:** Taking photographs of a paper book with your phone and converting them into computer-editable text.
9. **LawLingo Example:** `data/raw/judgments/2025/2025_INSC_147.pdf` $\to$ 16 pages, 35,161 characters extracted.
10. **Failure Consequence:** If the PDF is scanned as images without OCR, extracted text is empty, rendering the judgment unindexable.
- *Status:* **IMPLEMENTED (Backend)**. Note: The web UI does not currently expose a drag-and-drop file upload route for end users.

---

### Stage 2: Text Cleaning & Header/Footer Stripping
1. **What happens?** Strips repetitive court watermarks, digital signature stamps, page numbers, and isolated header banners without deleting substantive legal prose.
2. **Why do we need it?** If every page repeats *"SUPREME COURT OF INDIA RECORD OF PROCEEDINGS"*, BM25 and vector search will falsely consider those words relevant.
3. **Input:** Raw extracted text.
4. **Output:** Clean legal prose preserving judge remarks, arguments, and quotes.
5. **File:** `src/preprocessing/extract_text.py` & `src/explainability/search_explainer.py`.
6. **Function/Class:** `clean_discourse_text(raw_text)` / `extract_pdf_text()`.
7. **Library / Algorithm:** Compiled regular expressions (`re.sub`).
8. **Analogy:** Removing the plastic wrapper and price tags from a book before putting it on the library shelf.
9. **LawLingo Example:** Regex strips `===== PAGE \d+ =====\s*` while preserving `Justice B.V. Nagarathna delivered the judgment`.
10. **Failure Consequence:** Noisy headers dilute TF-IDF weights and skew semantic embeddings.
- *Status:* **IMPLEMENTED**.

---

### Stage 3: Unicode & Text Normalization
1. **What happens?** Normalizes curly quotes (`’`, `”`), smart hyphens (`—`, `–`), non-breaking spaces (`\xa0`), and multiple whitespaces into clean ASCII/standard Unicode.
2. **Why do we need it?** A query using standard hyphen `-` in `Section 498-A` will fail to match a text using em-dash `—` unless normalized.
3. **Input:** Uncleaned legal text with typographic symbols.
4. **Output:** Normalized UTF-8 string.
5. **File:** `src/retrieval/bm25_retriever.py` & `src/intelligence/entity_intelligence.py`.
6. **Function/Class:** `legal_tokenize()` / `normalize_statute_name()`.
7. **Library / Algorithm:** Python `unicodedata` & regex.
8. **Analogy:** Making sure everyone spells names with standard letters rather than calligraphy so the computer can recognize them.
9. **LawLingo Example:** `“Section 438”` $\to$ `"Section 438"`.
10. **Failure Consequence:** Tokenizer breaks words into odd fragments or fails exact match lookups.
- *Status:* **IMPLEMENTED**.

---

### Stage 4: Sentence & Paragraph Segmentation
1. **What happens?** Splits continuous judgment text into individual paragraphs and sentences while tracking exact character offsets (`[char_start:char_end]`).
2. **Why do we need it?** Supreme Court judgments are 50,000+ characters. Transformers have a 512-token limit. Furthermore, legal citations and rhetorical roles exist at the paragraph level.
3. **Input:** Normalized judgment text.
4. **Output:** List of paragraph dictionaries with `{"paragraph_index": i, "text": "...", "char_start": s, "char_end": e}`.
5. **File:** `src/pipeline/integrated_pipeline.py`.
6. **Function/Class:** `LawLingoPipeline.segment_paragraphs()`.
7. **Library / Algorithm:** Double-newline and numbered list delimiter regex (`re.split(r'\n\s*\n')`).
8. **Analogy:** Slicing a long loaf of bread into individual sandwich slices.
9. **LawLingo Example:** Slices `2024_INSC_7` into 82 distinct numbered paragraphs with verified offsets.
10. **Failure Consequence:** Inaccurate character offsets in UI and truncated paragraphs during model inference.
- *Status:* **IMPLEMENTED**.

---

### Stage 5: Legal Tokenization
1. **What happens?** Splits text into legal tokens (words, alphanumeric codes like `498A`, `16(c)`).
2. **Why do we need it?** Standard English tokenizers split `498A` into `498` and `A`, destroying the statutory identity of Section 498A IPC.
3. **Input:** Raw text string.
4. **Output:** List of lowercased legal word tokens: `["section", "498a", "cruelty", "quashing"]`.
5. **File:** `src/retrieval/bm25_retriever.py`.
6. **Function/Class:** `legal_tokenize(text)`.
7. **Library / Algorithm:** Custom regex `r"\b[A-Za-z0-9]+(?:[-/][A-Za-z0-9]+)*\b"`.
8. **Analogy:** Sorting words into labeled containers without cutting composite codes in half.
9. **LawLingo Example:** `"Section 482 Cr.P.C."` $\to$ `["section", "482", "cr", "p", "c"]`.
10. **Failure Consequence:** Legal section lookups return zero hits in BM25.
- *Status:* **IMPLEMENTED**.

---

### Stage 6: Lemmatization (Audit Finding: Bypassed by Design)
1. **What happens?** Lemmatization reduces words to their root dictionary form (e.g., *"running"* $\to$ *"run"*).
2. **Why was it modified/bypassed in LawLingo?** General-purpose NLP libraries (like spaCy or NLTK) often lemmatize legal terms inappropriately (e.g., reducing legal term *"damages"* [monetary compensation] to *"damage"* [physical harm], or corrupting section codes).
3. **Implementation Status:** **INTENTIONALLY BYPASSED**. LawLingo relies on custom legal tokenization for BM25 and subword WordPiece embeddings (`InLegalBERT`) for neural tasks, preserving legal semantic fidelity.
4. **Analogy:** Choosing not to translate a doctor's medical Latin into slang because the exact Latin word has a precise technical meaning.
- *Status:* **ARCHITECTURAL CHOICE — BYPASSED TO PRESERVE LEGAL PRECISION**.

---

### Stage 7: Query Analysis & Statutory Extraction
1. **What happens?** Analyzes the user's search query to identify specific statutory codes (e.g., `IPC`, `CrPC`, `PMLA`) and provisions (`Article 21`, `Section 438`).
2. **Why do we need it?** Enables the search engine to understand if the user asked a general question or asked about a specific statute.
3. **Input:** Query string (e.g., `"anticipatory bail under Article 21 and Section 438 CrPC"`).
4. **Output:** Query analysis dictionary with `tokenized_terms`, `identified_sections`, and `identified_statutes`.
5. **File:** `src/explainability/search_explainer.py`.
6. **Function/Class:** `SearchExplainer.analyze_query(query)`.
7. **Library / Algorithm:** Deterministic statutory regex matching with dictionary expansion.
8. **Analogy:** A receptionist listening to a customer and immediately writing down *"Bail Department, Article 21"*.
9. **LawLingo Example:** Query `"quashing under Section 482 CrPC"` $\to$ `identified_sections: ["Section 482"]`, `identified_statutes: ["Code of Criminal Procedure, 1973"]`.
10. **Failure Consequence:** Section-specific boosting cannot be applied during candidate explanation.
- *Status:* **IMPLEMENTED**.

---

### Stage 8: Document Chunking
1. **What happens?** Splits long judgments into sliding windows of **512 tokens** with a **64-token overlap**.
2. **Why do we need it?** Deep learning models (`MiniLM-L6-v2`) have a 512 maximum sequence length. Overlap prevents crucial sentences from being cut in half at window borders.
3. **Input:** 2,488 preprocessed judgments.
4. **Output:** 70,711 passage records stored in `data/processed/legal_chunks.parquet`.
5. **File:** `scripts/build_retrieval_storage.py`.
6. **Function/Class:** `build_chunks_catalog()`.
7. **Library / Algorithm:** Sliding-window token stride via PyArrow.
8. **Analogy:** Chopping a long scroll into overlapping pages so each page fits inside an envelope.
9. **LawLingo Example:** Judgment `2023_INSC_1008` (144,422 bytes) is split into 48 overlapping chunks.
10. **Failure Consequence:** Out-of-memory errors in PyTorch and truncated semantic embeddings.
- *Status:* **IMPLEMENTED**.

---

### Stage 9: BM25 Lexical Index Construction
1. **What happens?** Builds an inverted index mapping every legal token to the chunk IDs that contain it, precomputing document lengths and term frequencies.
2. **Why do we need it?** Scanning 70,711 passages sequentially on every search query would take 30 seconds; an inverted index returns candidate matches in under **10 milliseconds**.
3. **Input:** `data/processed/legal_chunks.parquet`.
4. **Output:** `data/indexes/bm25/bm25_model.pkl` (112 MB) + `chunk_catalog.parquet` (61 MB).
5. **File:** `src/retrieval/bm25_retriever.py` & `scripts/build_bm25_index.py`.
6. **Function/Class:** `BM25Retriever.build_index()` / `rank_bm25.BM25Okapi`.
7. **Library / Algorithm:** `rank-bm25` implementing BM25Okapi ($k_1=1.5, b=0.75$).
8. **Analogy:** Creating the comprehensive alphabetical index at the very back of a legal encyclopedia.
9. **LawLingo Example:** Term `"498a"` points directly to 482 specific chunk pointers with precomputed IDF weights.
10. **Failure Consequence:** Keyword retrieval fails completely.
- *Status:* **IMPLEMENTED**.

---

### Stage 10: Dense Semantic Vector Indexing
1. **What happens?** Passes each of the 70,711 passages through `sentence-transformers/all-MiniLM-L6-v2`, generating a 384-dimensional floating-point vector for each passage.
2. **Why do we need it?** Enables conceptual search. Text containing *"freedom of speech"* will be placed close to text containing *"expression and press"* in vector space.
3. **Input:** `data/processed/legal_chunks.parquet`.
4. **Output:** `data/indexes/semantic/chunk_embeddings.npy` (108 MB matrix: shape $70711 \times 384$).
5. **File:** `src/retrieval/semantic_retriever.py` & `scripts/build_semantic_index.py`.
6. **Function/Class:** `SemanticRetriever.build_index()` / `SentenceTransformer.encode()`.
7. **Library / Algorithm:** PyTorch + Hugging Face Transformers (`MiniLM-L6-v2`).
8. **Analogy:** Giving every legal passage a GPS coordinate on a 384-dimensional map of legal concepts.
9. **LawLingo Example:** Passage on anticipatory bail receives vector `[-0.0421, 0.0812, ..., 0.0119]`.
10. **Failure Consequence:** Semantic search fails; system defaults to keyword-only search.
- *Status:* **IMPLEMENTED**.

---

### Stage 11: Candidate Keyword Retrieval (BM25)
1. **What happens?** When a query arrives, `BM25Retriever` tokenizes it and calculates Okapi BM25 scores across all 70,711 passages:
   $$\text{Score}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D) \cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$
2. **Why do we need it?** Identifies top lexical matches matching query numbers, sections, and case names.
3. **Input:** Query string + candidate depth (default 50).
4. **Output:** Ranked list of candidates with `bm25_rank` and `bm25_score`.
5. **File:** `src/retrieval/bm25_retriever.py`.
6. **Function/Class:** `BM25Retriever.retrieve()`.
7. **Library / Algorithm:** `rank_bm25.BM25Okapi.get_scores()`.
8. **Analogy:** Checking which chapters have the highest density of the exact words in the search request.
9. **LawLingo Example:** Query `"Section 45 PMLA"` $\to$ `2024_INSC_637` (*Prem Prakash*) ranked **#1** with raw BM25 score $34.21$.
10. **Failure Consequence:** Keyword evidence absent from hybrid fusion.
- *Status:* **IMPLEMENTED**.

---

### Stage 12: Candidate Semantic Retrieval
1. **What happens?** Encodes the query into a 384-dimensional vector using `MiniLM-L6-v2`, then computes cosine similarity against all 70,711 precomputed passage embeddings:
   $$\text{Cosine}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}$$
2. **Why do we need it?** Discovers relevant cases that explain the concept using different vocabulary.
3. **Input:** Query string + candidate depth (default 50).
4. **Output:** Ranked list of candidates with `semantic_rank` and `semantic_score`.
5. **File:** `src/retrieval/semantic_retriever.py`.
6. **Function/Class:** `SemanticRetriever.retrieve()`.
7. **Library / Algorithm:** PyTorch matrix multiplication or NumPy dot-product.
8. **Analogy:** Measuring the distance on a map between the user's intent and each legal case.
9. **LawLingo Example:** Query `"personal liberty"` $\to$ `2023_INSC_311` (*Mohd Muslim*) ranked **#1** with cosine similarity $0.765$.
10. **Failure Consequence:** Search relies solely on exact keywords.
- *Status:* **IMPLEMENTED**.

---

### Stage 13: Reciprocal Rank Fusion (RRF)
1. **What happens?** Merges the ranked list from BM25 and the ranked list from Semantic Retrieval using Reciprocal Rank Fusion:
   $$\text{RRF\_Score}(d) = \sum_{m \in \{\text{BM25}, \text{Semantic}\}} \frac{w_m}{k + \text{rank}_m(d)}$$
   where $k = 60$, and $w = 1.0$.
2. **Why do we need it?** Raw BM25 scores (e.g. $35.4$) and cosine similarities (e.g. $0.78$) are on completely different mathematical scales and cannot simply be added together. RRF relies purely on positional ranks, eliminating scale mismatch and manual weight tuning.
3. **Input:** BM25 candidates list + Semantic candidates list.
4. **Output:** Combined list sorted by `rrf_score`.
5. **File:** `src/retrieval/hybrid_retriever.py`.
6. **Function/Class:** `reciprocal_rank_fusion(bm25_results, sem_results, k=60)`.
7. **Library / Algorithm:** Cormack et al. Reciprocal Rank Fusion ($k=60$).
8. **Analogy:** Two Olympic judges rank skaters. Instead of adding their arbitrary subjective points, you add $\frac{1}{60 + \text{Rank}}$.
9. **LawLingo Example:** A case ranked #1 in BM25 and #1 in Semantic gets:
   $$\text{RRF} = \frac{1}{60 + 1} + \frac{1}{60 + 1} = \frac{1}{61} + \frac{1}{61} \approx 0.032787$$
10. **Failure Consequence:** Rankings collapse into a single modality.
- *Status:* **IMPLEMENTED**.

---

### Stage 14: Top-K Document Selection & Diversification
1. **What happens?** Aggregates passage-level scores to the document level and selects the top $K$ unique judgments (default $K=5$).
2. **Why do we need it?** A 100-page judgment has 50 chunks. Without document aggregation, the top 5 results could all be from the *same* case.
3. **Input:** Fusion candidate list + parameter `top_k=5`.
4. **Output:** Top $K$ distinct judgments with metadata.
5. **File:** `src/retrieval/hybrid_retriever.py`.
6. **Function/Class:** `HybridRetriever.retrieve(mode="document", diversify=True)`.
7. **Library / Algorithm:** Max-pooling over chunk ranks grouped by `document_key`.
8. **Analogy:** When asking for top 5 movies, making sure you don't get Star Wars 1, 2, 3, 4, 5.
9. **LawLingo Example:** Collapses multiple matching chunks of `2025_INSC_1114` into a single top-ranked document entry.
10. **Failure Consequence:** Result list dominated by duplicate mentions of one long judgment.
- *Status:* **IMPLEMENTED**.

---

### Stage 15: LegalNER Named Entity Recognition
1. **What happens?** Passes retrieved judgment text through the fine-tuned `law-ai/InLegalBERT` token classification model to extract 8 legal entity classes: `PERSON`, `ORGANIZATION`, `COURT`, `LOCATION`, `STATUTE`, `SECTION`, `CASE_CITATION`, `DATE`.
2. **Why do we need it?** Enables users to instantly see which statutes, sections, judges, and precedents appear in the retrieved case without reading 50 pages.
3. **Input:** Text of retrieved judgment.
4. **Output:** List of entities with character offsets, category tags, and model confidence.
5. **File:** `src/pipeline/ner_inference.py`.
6. **Function/Class:** `LegalNERInferenceService.extract_entities(text)`.
7. **Library / Algorithm:** InLegalBERT + BIO decoding with word-boundary alignment (`enc.word_ids()`).
8. **Analogy:** A legal highlighter that automatically marks judges in green, statutes in yellow, and sections in blue.
9. **LawLingo Example:** Identifies `"Section 438"` as `SECTION` (offsets `[84:87]`, conf $0.99$).
10. **Failure Consequence:** Entity badges absent from search explanation.
- *Status:* **IMPLEMENTED**.

---

### Stage 16: Rhetorical Role Classification
1. **What happens?** Passes paragraphs through fine-tuned `law-ai/InLegalBERT` sequence classification to label discourse roles: `FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`.
2. **Why do we need it?** A lawyer looking for the binding rule (*Ratio Decidendi*) only wants to read `REASONING` paragraphs, not procedural history.
3. **Input:** Segmented paragraphs from retrieved judgment.
4. **Output:** Role probability distribution per paragraph + highlighted ratio decidendi.
5. **File:** `src/pipeline/rhetorical_inference.py`.
6. **Function/Class:** `RhetoricalRoleInferenceService.classify_paragraph(text)`.
7. **Library / Algorithm:** InLegalBERT sequence classification + query-aware salient paragraph scoring.
8. **Analogy:** Dividing a trial movie into chapters: Background Story, The Charge, The Arguments, The Judge's Ruling.
9. **LawLingo Example:** Highlights paragraph 14 of `2025_INSC_1114` as primary ratio decidendi evidence.
10. **Failure Consequence:** Users must hunt manually through long texts for the judge's reasoning.
- *Status:* **IMPLEMENTED**.

---

### Stage 17: Precedent Citation Extraction & Case Graph Resolution
1. **What happens?** Scans the text for formal reporter citations (e.g., `[2024] 9 S.C.R. 257`, `2024 INSC 669`, `(2020) 9 SCC 471`). Checks if the cited case exists in the 2023–2025 corpus lookup index (`source_lookup.parquet`).
2. **Why do we need it?** Reveals the precedent network. Distinguishes whether the cited case is inside our searchable database or an external historical authority.
3. **Input:** Full judgment text.
4. **Output:** Dictionary of resolved intra-corpus citations, external precedents, and directed citation graph edges.
5. **File:** `src/intelligence/citation_intelligence.py`.
6. **Function/Class:** `CitationIntelligenceModule.extract_and_resolve_citations()`.
7. **Library / Algorithm:** Multi-pattern legal reporter regex matching + Parquet hash table lookup.
8. **Analogy:** Looking up hyperlinks in Wikipedia to see which link to other local articles vs. external websites.
9. **LawLingo Example:** Resolves that `2025_INSC_1114` directly cites `2024_INSC_669` inside the corpus (`RESOLVED_INTRA_CORPUS`).
10. **Failure Consequence:** Precedent network visualization disabled.
- *Status:* **IMPLEMENTED**.

---

### Stage 18: SearchExplainer Synthesis & Provenance Verification
1. **What happens?** Combines retrieval rankings, RRF mathematical decomposition, query term overlap, deduplicated entities, salient discourse paragraphs, and citation graphs into a structured `ExplainableSearchResponse`. Verifies character offsets against raw disk text.
2. **Why do we need it?** Fulfills the "Zero Black Box" mandate. Gives the user evidence-backed explanations of *why* this judgment was retrieved.
3. **Input:** Raw retriever candidates + judgment intelligence outputs.
4. **Output:** `ExplainableSearchResponse` dataclass.
5. **File:** `src/explainability/search_explainer.py`.
6. **Function/Class:** `SearchExplainer.explain_search(query, top_k=5)`.
7. **Library / Algorithm:** Structured data synthesis and disk offset verification.
8. **Analogy:** A legal clerk assembling a comprehensive case dossier with page tabs for the senior advocate.
9. **LawLingo Example:** Produces structured record for `2025_INSC_1114` showing BM25 rank #1 (52.3% share), Semantic rank #7 (47.7% share), verified offsets `[26331:28500]`.
10. **Failure Consequence:** Results lack explainability and offset verification.
- *Status:* **IMPLEMENTED**.

---

### Stage 19: FastAPI REST API Serialization
1. **What happens?** FastAPI receives the `ExplainableSearchResponse`, converts dataclasses to pure JSON, logs execution profile timings, and returns an HTTP 200 response to the client.
2. **Why do we need it?** Provides a clean decoupled interface between the Python NLP backend and web/mobile frontends.
3. **Input:** `ExplainableSearchResponse` dataclass.
4. **Output:** HTTP JSON response.
5. **File:** `app/main.py`.
6. **Function/Class:** `POST /api/search` handler.
7. **Library / Algorithm:** `FastAPI` + `Pydantic` + `Uvicorn`.
8. **Analogy:** The waiter who takes the chef's finished plate from the kitchen and carries it to the dining table.
9. **LawLingo Example:** Emits JSON containing `execution_profile_ms: {"retrieval_ms": 1120, "explanation_ms": 980, "api_total_ms": 2100}`.
10. **Failure Consequence:** Frontend receives HTTP 500 error.
- *Status:* **IMPLEMENTED**.

---

### Stage 20: React.js Courtroom UI Rendering
1. **What happens?** The React frontend receives the JSON payload. Framer Motion animates the result cards into view. Users can expand cards, toggle between Retrieval Decomposition, LegalNER Badges, Rhetorical Roles, and Citation Networks, or click "Full Text" to open the authentic judgment drawer.
2. **Why do we need it?** Delivers an intuitive, professional, courtroom-themed user experience for legal professionals.
3. **Input:** REST API JSON response.
4. **Output:** Interactive DOM elements in the user's browser.
5. **File:** `frontend/src/App.jsx`, `SearchResults.jsx`, `JudgmentCard.jsx`.
6. **Function/Class:** React Functional Components with Tailwind CSS styling and Framer Motion transitions.
7. **Library / Algorithm:** React 18 + Tailwind CSS + Framer Motion.
8. **Analogy:** Presenting the evidence cleanly on the courtroom display screen for the judge.
9. **LawLingo Example:** Renders interactive gold-bordered card for *Anna Waman Bhalerao v. State of Maharashtra* with clickable tabs.
10. **Failure Consequence:** User sees a blank screen or connection error alert.
- *Status:* **IMPLEMENTED**.

