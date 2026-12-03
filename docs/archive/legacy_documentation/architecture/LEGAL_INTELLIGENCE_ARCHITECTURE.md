# LawLingo Legal Intelligence Architecture Specification
**Document ID:** `LL-ARCH-INTEL-2026-V1`  
**Version:** 3.0.0 (Phase 3 Enhancement)  
**System Classification:** Production Non-Generative Legal NLP & Knowledge Layer  

---

## 1. Architectural Overview & System Design

The **LawLingo Legal Intelligence Layer** elevates the search platform from a document retriever into an interconnected, explainable legal knowledge network. It synthesizes four specialized components into a unified semantic architecture:

```
                                  +---------------------------------------+
                                  |         User Legal Query              |
                                  +---------------------------------------+
                                                      |
                                                      v
                                  +---------------------------------------+
                                  |     Hybrid Retriever (RRF k=60)       |
                                  |   BM25 (k1=1.5, b=0.75) + all-MiniLM  |
                                  +---------------------------------------+
                                                      | Top-K Candidate Judgments
                                                      v
+----------------------------------------------------------------------------------------------------+
|                                    LEGAL INTELLIGENCE SERVICE                                      |
+----------------------------------------------------------------------------------------------------+
|                                                                                                    |
|   +--------------------------+  +--------------------------+  +--------------------------------+   |
|   |   Entity Intelligence    |  |  Citation Intelligence   |  |    Rhetorical Intelligence     |   |
|   |                          |  |                          |  |                                |   |
|   | - Token Classification   |  | - Regex Matcher          |  | - Sequence Classification      |   |
|   | - InLegalBERT Checkpoint |  | - Canonical Matcher      |  | - InLegalBERT Checkpoint       |   |
|   | - Deterministic Normal-  |  | - Corpus Resolution     |  | - 7 Discourse Roles: FACTS,    |   |
|   |   ization (Statutes,     |  | - Directed CITES Edges   |  |   ISSUES, ARGUMENTS, EVIDENCE, |   |
|   |   Courts, Sections)      |  | - Provenance Tracking    |  |   REASONING, DECISION, PROC.   |   |
|   +--------------------------+  +--------------------------+  +--------------------------------+   |
|                 |                             |                                |                   |
|                 +-----------------------------+--------------------------------+                   |
|                                               |                                                    |
|                                               v                                                    |
|                           +---------------------------------------+                                |
|                           |       Legal Case Knowledge Graph      |                                |
|                           |                                       |                                |
|                           | - Zero-Infrastructure In-Memory Graph |                                |
|                           | - Nodes: CASE, PARTY, ORG, COURT,     |                                |
|                           |   STATUTE, SECTION, PARAGRAPH         |                                |
|                           | - Edges: CITES, INVOLVES, INVOKES,    |                                |
|                           |   REFERENCES, HAS_PARAGRAPH           |                                |
|                           | - D3.js Network & JSON Serialization  |                                |
|                           +---------------------------------------+                                |
+----------------------------------------------------------------------------------------------------+
                                                |
                                                v
                    +-------------------------------------------------------+
                    |  Enriched Search Results + Interactive Case Network   |
                    +-------------------------------------------------------+
```

---

## 2. Entity Intelligence Module

The `EntityIntelligenceModule` (`src/intelligence/entity_intelligence.py`) extracts, structures, and normalizes legal entities across six core categories without performing speculative or probabilistic entity clustering.

### 2.1 Supported Entity Schema

| Category | Definition | Extraction Engine | Normalization Behavior |
| :--- | :--- | :--- | :--- |
| **`STATUTE`** | Legislative Acts, Codes, and Ordinances | Citation Extractor + LegalNER | Deterministic mapping of acronyms (`IPC`, `CrPC`, `CPC`, `PMLA`, `HMA`) to canonical titles. |
| **`SECTION`** | Specific statutory provisions, clauses, and constitutional articles | Citation Extractor + LegalNER | Normalization of prefixes (`u/s 482`, `Sec. 482` $\to$ `Section 482`; `Art. 21` $\to$ `Article 21`). |
| **`COURT`** | Judicial forums and tribunals | LegalNER Token Classifier | Institutional mapping (`Hon'ble Apex Court` $\to$ `Supreme Court of India`; `Delhi HC` $\to$ `High Court of Delhi`). |
| **`PERSON`** | Litigants, counsels, and judicial officers | LegalNER Token Classifier | Punctuation and judicial title cleaning (`Mr.`, `Adv.`, `Justice`, `J.`) without lossy name deduplication. |
| **`ORGANIZATION`** | Corporate entities, banks, law enforcement, and government bodies | LegalNER Token Classifier | Acronym preservation (`CBI`, `SFIO`, `State of UP`, `RBI`). |
| **`CASE_CITATION`** | Cross-judgment citations | Citation Extractor + LegalNER | Standardized legal citation formatting (SCR, SCC, AIR, Neutral). |

### 2.2 Section-to-Statute Proximity Linkage
The module implements deterministic contextual binding:
- When a `SECTION` entity (e.g. `Section 482`) occurs within a proximate window of a governing `STATUTE` (e.g. `Code of Criminal Procedure, 1973`), the module binds them via a `parent_statute` pointer tagged with `linkage: DETERMINISTIC_PROXIMITY`.
- If no governing act is lexically identifiable within the local context, the entity remains explicitly `UNLINKED` to prevent hallucinated statutory parentage.

---

## 3. Citation Intelligence Module

The `CitationIntelligenceModule` (`src/intelligence/citation_intelligence.py`) resolves references across the 2,488 Supreme Court judgments in the 2023–2025 corpus and establishes directed cross-judgment relationships.

### 3.1 Three-Tier Resolution Taxonomy

```
                          [Extracted Case Citation]
                                      |
                   +------------------+------------------+
                   |                                     |
             [Format Valid]                       [Format Missing
                   |                               Volume/Page]
         +---------+---------+                           |
         |                   |                           v
   [In 2023-2025       [Outside 2023-2025           AMBIGUOUS
      Corpus]             Corpus]                        |
         |                   |                    "Insufficient
         v                   v                     information
      RESOLVED      UNRESOLVED_EXTERNAL_           for unique
         |               PRECEDENT                 identification"
    Exact Match              |
   to Document     Valid Precedent (SCC,
       Key         pre-2023 SCR, AIR, HC)
```

1. **`RESOLVED`**: Exact deterministic resolution to a canonical corpus judgment in `data/processed/source_lookup.parquet`.
   - Examples: `2023 INSC 1007` $\to$ `2023_INSC_1007`; `[2023] 4 SCR 382` $\to$ `2023_INSC_329`.
   - Generates a directed `(Case A) -[CITES]-> (Case B)` edge with metadata.
2. **`UNRESOLVED_EXTERNAL_PRECEDENT`**: Valid citations to older landmark authorities or external reporter series not indexed in the 2023–2025 3-year corpus.
   - Examples: `(1978) 1 SCC 248` (*Maneka Gandhi*); `[1977] 2 SCR 52`; `AIR 1980 SC 1632`.
   - Preserves complete reporter type, volume, and page without generating speculative document keys.
3. **`AMBIGUOUS`**: Citation strings with incomplete numerical attributes or conflicting candidates.

---

## 4. Rhetorical Intelligence Module

The `RhetoricalIntelligenceModule` (`src/intelligence/rhetorical_intelligence.py`) parses judgment texts into functional discourse units using fine-tuned `law-ai/InLegalBERT` sequence classification.

### 4.1 Discourse Categories & Functional Semantics

- **`FACTS`**: Factual background, transaction chronology, and procedural origin of litigation.
- **`ISSUES`**: Explicit points of law framed for determination by the bench.
- **`ARGUMENTS`**: Submissions by Appellants, Respondents, Intervenors, and Amicus Curiae.
- **`EVIDENCE`**: Deposition records, documentary exhibits, and forensic materials.
- **`REASONING`**: Judicial analysis, ratio decidendi, and precedent interpretation.
- **`DECISION`**: Operative orders, decrees, directions, and final disposal declarations.
- **`PROCEDURAL`**: Formal notices, registry listings, and administrative bench notices.

### 4.2 Academic Verification Disclaimers
In accordance with legal AI governance, all rhetorical role labels are accompanied by provenance metadata:
```json
"verification_metadata": {
  "is_legally_verified": false,
  "status": "UNVERIFIED_MODEL_PREDICTION",
  "model": "law-ai/InLegalBERT (Fine-Tuned Sequence Classifier)",
  "disclaimer": "Predicted rhetorical label for academic indexing; not certified legal fact."
}
```

---

## 5. Case Relationship Layer (`LegalCaseGraph`)

The `LegalCaseGraph` (`src/intelligence/case_graph.py`) is an in-memory, relational graph model that connects legal entities and documents without external graph database dependencies (e.g., Neo4j).

### 5.1 Graph Schema

#### Node Types
- `CASE`: Primary judgment node (`document_key`, `title`, `year`, `court`, `disposal`).
- `PARTY`: Individual litigant or counsel (`PERSON`).
- `ORGANIZATION`: Institutional party, agency, or corporation (`ORGANIZATION`).
- `COURT`: Adjudicating or lower appellate court (`COURT`).
- `STATUTE`: Governing legislative enactment (`STATUTE`).
- `SECTION`: Specific statutory provision or constitutional article (`SECTION`).
- `PARAGRAPH`: Discourse unit (`document_key`, `paragraph_index`, `rhetorical_role`, `confidence`).

#### Edge Types
- `CITES`: `Case` $\to$ `Case` (Resolution status, raw text, reporter, snippet).
- `INVOLVES_PARTY`: `Case` $\to$ `Party` / `Organization` (Litigation role, confidence).
- `DECIDED_BY_COURT`: `Case` $\to$ `Court`.
- `REFERENCES_STATUTE`: `Case` $\to$ `Statute`.
- `INVOKES_SECTION`: `Case` $\to$ `Section`.
- `CONTAINS_SECTION`: `Statute` $\to$ `Section`.
- `HAS_PARAGRAPH`: `Case` $\to$ `Paragraph`.

### 5.2 Traversal APIs & Export Formats
- `get_case_subgraph(document_key)`: Extracts the 1-hop neighborhood for visual graph rendering.
- `get_citations_made_by(document_key)`: Lists all target precedents cited by a judgment.
- `get_citing_cases(document_key)`: Identifies future cases in the corpus citing a judgment (jurisprudential impact).
- `get_cases_referencing_statute(statute_name)`: Inverts the graph to find all judgments relying on a statute.
- `to_d3_network()`: Serializes nodes and links directly into standard D3.js force-directed graph schema.

---

## 6. End-to-End Orchestration Workflow

The `LegalIntelligenceService` (`src/intelligence/legal_intelligence_service.py`) coordinates search and intelligence:

1. **Retrieval Stage:** Executes lexical (BM25) and dense semantic search, fusing candidates via RRF ($k=60$).
2. **Text Hydration:** Loads authoritative full judgment texts from `data/processed/preprocessed/<YEAR>/`.
3. **Intelligence Processing:** Executes LegalNER, Rhetorical Role classification, and Citation extraction in parallel across candidate judgments.
4. **Graph Construction:** Populates the shared query knowledge graph with all discovered cases, entities, and relationships.
5. **Enriched Delivery:** Returns candidate documents enriched with ratio excerpts, operative decision passages, resolved precedent networks, and graph visualizations.

---

## 7. Strict Research Governance & Integrity Controls

1. **No Generative Hallucination:** All extracted entities and citations are produced by token classification models, deterministic regex engines, and parquet corpus lookup. Zero generative LLMs or external APIs are used.
2. **Provenance Preservation:** Every entity, citation, and rhetorical paragraph preserves exact start/end character offsets, paragraph index, and source identifier.
3. **Retrieval Integrity:** Retrieval rankings, BM25 scores, cosine similarities, and RRF scores are preserved without modification.
4. **Data Isolation:** All existing indexes (`data/indexes/`), training datasets (`data/training/`), and model checkpoints (`models/`) remain completely untouched.

