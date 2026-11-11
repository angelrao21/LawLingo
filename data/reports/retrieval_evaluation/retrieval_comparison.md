# LawLingo — Phase 2: Comprehensive Retrieval Evaluation Report
**Document ID:** `LL-EVAL-RET-2026-PHASE2`  
**Evaluation Date:** November 3, 2026  
**Evaluator:** Senior NLP Research Engineer (LawLingo Platform)  
**Corpus Scope:** Supreme Court of India Judgments (2023–2025) — 70,711 Chunks across 2,488 Cases  
**Benchmark Set:** 35 Graded Query-Document Annotations across 5 Benchmark Queries (`data/evaluation/ground_truth_testset.csv`)  
**Associated Artifacts:**
- Machine-Readable Metrics: [`data/reports/retrieval_evaluation/retrieval_metrics.json`](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/retrieval_metrics.json)
- Comparison Visualization: [`data/reports/retrieval_evaluation/retrieval_metric_comparison.svg`](file:///Users/angelrao/Desktop/LawLingo/data/reports/retrieval_evaluation/retrieval_metric_comparison.svg)

---

## 1. Executive Summary & Benchmark Scorecard

This report delivers a rigorous, comparative evaluation of LawLingo's three information retrieval engines:
1. **`BM25Retriever`**: Classical lexical search using BM25Okapi ($k_1=1.5, b=0.75$) with deterministic legal tokenization and compound section preservation.
2. **`SemanticRetriever`**: Dense embedding retrieval powered by `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional normalized vectors, cosine similarity).
3. **`HybridRetriever`**: Non-generative rank-level fusion combining BM25 and Semantic candidates using **Reciprocal Rank Fusion (RRF)**:
   $$\text{RRF\_Score}(d) = \frac{w_{\text{bm25}}}{k + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{semantic}}}{k + \text{rank}_{\text{semantic}}(d)}$$
   configured with default smoothing constant $k=60$ and equal channel weights ($w_{\text{bm25}}=1.0, w_{\text{semantic}}=1.0$).

All evaluations were executed on the untouched, production-grade 2023–2025 index in **document retrieval mode** (aggregating chunk scores to judgment level via `max` strategy with case diversification enabled). Zero index files or ranking functions were modified during this audit.

### 1.1 Comparative Benchmark Scorecard

| Evaluation Metric | BM25Retriever | SemanticRetriever | HybridRetriever (RRF) | Hybrid vs. BM25 | Hybrid vs. Semantic |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Precision@5 (Strict, rel $\ge$ 2)** | 0.4000 | 0.4000 | **0.8800** | **+120.0%** | **+120.0%** |
| **Precision@10 (Strict, rel $\ge$ 2)** | 0.3800 | 0.3800 | **0.5000** | **+31.6%** | **+31.6%** |
| **Recall@5 (Strict, rel $\ge$ 2)** | 0.4000 | 0.4000 | **0.8800** | **+120.0%** | **+120.0%** |
| **Recall@10 (Strict, rel $\ge$ 2)** | 0.7600 | 0.7600 | **1.0000** | **+31.6%** | **+31.6%** |
| **MRR@10 (Strict, rel $\ge$ 2)** | 0.7500 | 0.5900 | **1.0000** | **+33.3%** | **+69.5%** |
| **nDCG@5 (Graded 0–2)** | 0.4715 | 0.4511 | **0.9262** | **+96.4%** | **+105.3%** |
| **nDCG@10 (Graded 0–2)** | 0.6403 | 0.6308 | **0.9755** | **+52.4%** | **+54.6%** |
| **Precision@5 (Lenient, rel $\ge$ 1)** | 0.4800 | 0.5200 | **1.0000** | **+108.3%** | **+92.3%** |
| **Recall@10 (Lenient, rel $\ge$ 1)** | 0.7000 | 0.7666 | **1.0000** | **+42.9%** | **+30.4%** |
| **Mean Latency (ms)** | 777.12 ms | 747.06 ms | 1,514.97 ms | +94.9% | +102.8% |
| **Median Latency (ms)** | 829.63 ms | 737.23 ms | 1,563.36 ms | +88.4% | +112.1% |
| **P95 Latency (ms)** | 880.26 ms | 788.53 ms | 1,629.93 ms | +85.2% | +106.7% |

*Note on Precision@10: Because each benchmark query contains exactly 5 Grade-2 relevant documents, the theoretical upper bound for Precision@10 is $5 / 10 = 0.5000$. HybridRetriever achieves this theoretical ceiling across all 5 benchmark queries.*

![Retrieval Metric Comparison](retrieval_metric_comparison.svg)

---

## 2. Benchmark Dataset Audit & Train/Test Leakage Inspection

To prevent data contamination and ensure academic integrity, all existing relevance-labelled candidate datasets in the repository were systematically audited prior to evaluation.

### 2.1 Audit of Existing Candidate Sources

1. **`data/training/similarity_pairs.parquet`**:
   - **Records:** 12 rows.
   - **Annotation Status:** `PROVISIONAL_CONNECTED_MATTER` (100%).
   - **Document Representation:** 6 of the 12 pairs link identical connected appeals from a single consolidated judgment: `GOVERNMENT OF NCT OF DELHI & ANR. versus SH. MANISH & ANR.` (`2023_INSC_108`).
   - **Audit Verdict: INSUFFICIENT AND BIASED FOR RETRIEVAL BENCHMARKING.** Connected-matter relationships reflect administrative court docket consolidation (co-accused or cross-appeals heard together), not semantic search relevance to topical user queries. Treating connected appeals as ground truth for general topical legal retrieval introduces severe selection bias and artificially skews metrics toward procedural duplicates. Consequently, this dataset was excluded from retrieval benchmarking.
2. **`data/evaluation/queries_template.csv`**:
   - **Records:** 10 query rows.
   - **Annotation Status:** All `relevance_grade` fields are empty (`Pending human legal expert verification`).
   - **Audit Verdict: UNANNOTATED.** Cannot be used for quantitative evaluation.
3. **`data/evaluation/ground_truth_testset.csv`**:
   - **Records:** 35 query-document pairs across 5 distinct legal domains.
   - **Relevance Grades:** 
     - `2` (Highly relevant, authoritative precedent on core legal question): 25 pairs (5 per query).
     - `1` (Partially relevant / marginal, addresses related principles or peripheral issues): 5 pairs (1 per query).
     - `0` (Negative control sample, deliberately off-target judgment): 5 pairs (1 per query).
   - **Annotator:** Senior Legal Researcher with explicit rationale notes per case.
   - **Audit Verdict: VALID FOR COMPREHENSIVE BENCHMARK EVALUATION.**

### 2.2 Document Split Breakdown and Leakage Analysis

In legal information retrieval, the entire collection of 2,488 Supreme Court judgments (comprising `train`, `val`, and `test` documents) is indexed into the search engine because an operational retriever must index the entire corpus. However, to evaluate whether supervised components induce document-level leakage, the 35 ground-truth judgments were mapped against `data/processed/document_splits.parquet`:

| Split | Count | Percentage | Queries Represented |
| :--- | :---: | :---: | :--- |
| **Train** | 21 | 60.0% | Q001 (3), Q002 (6), Q003 (5), Q004 (3), Q005 (4) |
| **Validation** | 8 | 22.9% | Q001 (1), Q002 (1), Q003 (1), Q004 (2), Q005 (3) |
| **Test (Strictly Isolated)** | 6 | 17.1% | Q001 (3), Q003 (1), Q004 (2) |
| **Total** | **35** | **100.0%** | **5 Benchmark Queries** |

#### Strict Test-Split Isolation Performance
To confirm that retrieval quality is not an artifact of document-level split leakage, we evaluated retriever recall specifically on the 5 strictly held-out `test` split documents with Grade 2 relevance (`2024_INSC_669`, `2024_INSC_625`, `2024_INSC_960`, `2024_INSC_750`, `2025_INSC_182`):

- **BM25Retriever Recall on Held-Out Test Cases:** **60.0%** (3/5 retrieved in top 10; missed `2024_INSC_960` and `2025_INSC_182`).
- **SemanticRetriever Recall on Held-Out Test Cases:** **100.0%** (5/5 retrieved in top 10).
- **HybridRetriever Recall on Held-Out Test Cases:** **100.0%** (5/5 retrieved in top 10).

**Finding:** The dense embeddings and RRF fusion generalize cleanly to untouched test split judgments without performance degradation, disproving document-split leakage as a driving factor for hybrid superiority.

---

## 3. Detailed Per-Query Comparative Breakdown

Below is the query-by-query analysis across all 5 benchmark legal queries.

```
+--------------------------------------------------------------------------------------------------+
| Query ID | Domain                     | BM25 P@5 / nDCG@10 | Sem P@5 / nDCG@10 | Hybrid P@5 / nDCG@10  |
+--------------------------------------------------------------------------------------------------+
| Q001     | Anticipatory Bail & Art 21 | 0.6000 / 0.8293    | 0.4000 / 0.8594   | 1.0000 / 1.0000       |
| Q002     | Article 21 Right to Life   | 0.4000 / 0.7928    | 0.8000 / 0.8242   | 0.8000 / 0.9403       |
| Q003     | Sec 498A Matrimonial IPC   | 0.4000 / 0.6900    | 0.2000 / 0.5480   | 0.8000 / 0.9687       |
| Q004     | Quashing of Criminal Proc. | 0.4000 / 0.3827    | 0.4000 / 0.6045   | 1.0000 / 1.0000       |
| Q005     | Regular Bail Principles    | 0.2000 / 0.5068    | 0.2000 / 0.3177   | 0.8000 / 0.9687       |
+--------------------------------------------------------------------------------------------------+
```

### 3.1 Query Q001: *"anticipatory bail and personal liberty"*
- **Legal Context:** Criminal procedure jurisprudence under Section 438 CrPC balanced against Article 21 fundamental liberty protections.
- **BM25 Results:** Ranks `2025_INSC_1114` (#1) and `2023_INSC_1008` (#2), but fills slots #3 and #5 with `2025_INSC_477` (SFIO corporate fraud, grade 1) and `2025_INSC_1067` (unrelated procedural matter). P@5: 0.6000, R@10: 0.8000.
- **Semantic Results:** Correctly retrieves all 5 relevant judgments within top 10 (R@10: 1.0000), but places false positives `2023_INSC_44` and `2024_INSC_1032` at #3 and #4. P@5: 0.4000.
- **Hybrid RRF Results:** **Perfect top-5 ranking (P@5: 1.0000, nDCG@10: 1.0000).**
  1. `2025_INSC_1114` (*Anna Waman Bhalerao v. State*) — Rel 2 (BM25 #1, Sem #1)
  2. `2023_INSC_1008` (*Priya Indoria v. State*) — Rel 2 (BM25 #2, Sem #2)
  3. `2024_INSC_669` (*Dhanraj Aswani v. Mulchandani*) — Rel 2 (BM25 #4, Sem #7)
  4. `2024_INSC_625` (*Shajan Skaria v. State of Kerala*) — Rel 2 (BM25 #8, Sem #6)
  5. `2023_INSC_612` (*Pratibha Manchanda v. State of Haryana*) — Rel 2 (BM25 #11, Sem #8)

### 3.2 Query Q002: *"Article 21 right to life and personal liberty"*
- **Legal Context:** Expansive constitutional bench jurisprudence interpreting fundamental rights horizontally and substantively.
- **BM25 Results:** Severe dilution due to term frequency explosion ("Article 21" appears in >1,400 judgments). Ranks `2023_INSC_1008` (an anticipatory bail procedural case mentioning Art 21) at #3. P@5: 0.4000, nDCG@10: 0.7928.
- **Semantic Results:** Strongly outperforms BM25 on precision (P@5: **0.8000** vs 0.4000). The semantic model captures constitutional jurisprudence concepts, surfacing 5-Judge Constitution Bench rulings: `2023_INSC_4` (*Kaushal Kishor*), `2024_INSC_280` (*M.K. Ranjitsinh* on climate change right to life), `2023_INSC_920` (*Supriyo*), and `2023_INSC_324` (*Madhyamam sealed-cover*).
- **Hybrid RRF Results:** P@5: **0.8000**, R@10: **1.0000**, nDCG@10: **0.9403**. RRF elevates `2025_INSC_1304` (*R. Rajendran v. Kamar Nisha* on bodily autonomy/DNA testing) from BM25 rank #2 into the top 5, while retaining the 4 landmark constitutional decisions surfaced by Semantic retrieval.

### 3.3 Query Q003: *"Section 498A cruelty and matrimonial disputes"*
- **Legal Context:** Criminal quashing and interpretation of cruelty under Section 498A Indian Penal Code versus civil marital breakdown.
- **BM25 Results:** Strongly anchors on the alphanumeric statutory token `"498A"`, placing `2024_INSC_953` (*Dara Lakshmi Narayana*) at #1 and `2024_INSC_1019` at #3. P@5: 0.4000, MRR@10: 1.0000.
- **Semantic Results:** Suffers from semantic drift toward civil divorce litigation. Because "matrimonial disputes" and "cruelty" feature heavily in civil divorce cases, Semantic ranks `2023_INSC_433` (*Rakesh Raman v. Kavita*, civil divorce under Hindu Marriage Act, Grade 1) at #1, and ranks off-topic cases `2023_INSC_814` and `2025_INSC_1051` in the top 4. P@5 drops to **0.2000** and MRR drops to **0.2000**.
- **Hybrid RRF Results:** P@5: **0.8000**, R@10: **1.0000**, nDCG@10: **0.9687**. BM25's statutory token anchoring suppresses Semantic's civil matrimonial false positives, promoting the 4 criminal quashing decisions under Section 498A IPC:
  - #1: `2024_INSC_953` (*Dara Lakshmi Narayana*) — Rel 2
  - #2: `2023_INSC_933` (*Paranagouda v. State of Karnataka*) — Rel 2
  - #3: `2023_INSC_433` (*Rakesh Raman v. Kavita*) — Rel 1
  - #4: `2024_INSC_1019` (*Digambar v. State of Maharashtra*) — Rel 2
  - #5: `2024_INSC_369` (*Achin Gupta v. State of Haryana*) — Rel 2

### 3.4 Query Q004: *"quashing of criminal proceedings"*
- **Legal Context:** Inherent powers of High Courts under Section 482 CrPC to prevent abuse of process and quash vexatious proceedings.
- **BM25 Results:** Catastrophic lexical dispersion. The phrase "criminal proceedings" appears in virtually every criminal appeal in the database. BM25 ranks non-quashing judgments `2025_INSC_840`, `2025_INSC_1153`, and `2024_INSC_869` in its top 3. The foundational precedent `2023_INSC_338` (*CBI v. Aryan Singh*) is buried at rank #14! P@5: 0.4000, MRR: **0.2500**, nDCG@10: **0.3827**.
- **Semantic Results:** Outperforms BM25 (nDCG@10: 0.6045 vs 0.3827), identifying quashing precedents `2024_INSC_846` at #2 and `2024_INSC_750` at #3, but introduces false positive `2025_INSC_917` at #1.
- **Hybrid RRF Results:** **Flawless retrieval performance (P@5: 1.0000, R@10: 1.0000, MRR: 1.0000, nDCG@10: 1.0000).**
  Mutual confirmation via RRF rescues `2023_INSC_338` (*CBI v. Aryan Singh*) from BM25 rank #14 directly to **#1**, ranks `2024_INSC_750` (*K. Bharthi Devi*) at **#2**, `2025_INSC_182` (*Naushey Ali*) at **#3**, `2024_INSC_846` (*Ramji Lal Bairwa*) at **#4**, and `2025_INSC_787` (*N.S. Gnaneshwaran*) at **#5**.

### 3.5 Query Q005: *"principles governing regular bail"*
- **Legal Context:** Standards for grant versus refusal of regular bail under Section 437/439 CrPC and statutory exceptions.
- **BM25 Results:** P@5: 0.2000, R@10: 0.8000, nDCG@10: 0.5068. Ranks false positive `2025_INSC_320` at #1.
- **Semantic Results:** Severe failure (P@5: **0.2000**, R@10: **0.4000**, nDCG@10: **0.3177**). Dense embeddings drift toward cases discussing bail cancellation and trial delays rather than core regular bail standards.
- **Hybrid RRF Results:** P@5: **0.8000**, R@10: **1.0000**, nDCG@10: **0.9687**. Rescues landmark rulings into the top 5:
  - #1: `2025_INSC_768` (*Kasireddy Upender Reddy v. State of A.P.*) — Rel 2
  - #2: `2025_INSC_100` (*Mohd. Tahir Hussain v. State*) — Rel 2
  - #3: `2025_INSC_1114` (*Anna Waman Bhalerao v. State*) — Rel 1
  - #4: `2024_INSC_687` (*Arvind Kejriwal v. CBI*) — Rel 2
  - #5: `2023_INSC_311` (*Mohd Muslim v. State*) — Rel 2

---

## 4. In-Depth Failure & Error Analysis

A qualitative audit of retrieval failures highlights why single-channel systems fail in legal search and how Hybrid RRF resolves these limitations.

```
+-------------------------------------------------------------------------------------------------------+
| Error Category       | System   | Case Key       | Query | Mechanism of Failure                       |
+-------------------------------------------------------------------------------------------------------+
| Statutory Dispersion | BM25     | 2025_INSC_840  | Q004  | Repeated keywords "criminal proceedings"   |
| Statutory Dispersion | BM25     | 2025_INSC_320  | Q005  | High TF of "bail" without standard doctrine|
| Conceptual Drift     | Semantic | 2023_INSC_433  | Q003  | Civil marital cruelty mistaken for 498A IPC|
| Conceptual Drift     | Semantic | 2023_INSC_660  | Q005  | Surface similarity without bail standards  |
| False Negative Miss  | BM25     | 2023_INSC_338  | Q004  | Key landmark buried at #14 due to low TF   |
| False Negative Miss  | Semantic | 2024_INSC_687  | Q005  | Landmark regular bail case omitted from top|
+-------------------------------------------------------------------------------------------------------+
```

### 4.1 BM25 Failure Modes: Term Frequency Explosion & Lexical Dispersion
1. **Keyword Over-Matching on Ubiquitous Phrases:**
   In Query Q004 (*"quashing of criminal proceedings"*), BM25 assigned high scores to judgments simply because the phrase *"criminal proceedings"* appeared repeatedly in procedural recitation. In `2025_INSC_840` and `2025_INSC_1153`, the proceedings were neither quashed nor was Section 482 interpreted; the phrase was merely descriptive.
2. **Precedent Submersion (False Negatives):**
   In `2023_INSC_338` (*CBI v. Aryan Singh*), the Supreme Court delivered a concise, authoritative judgment reprimanding High Courts for conducting mini-trials under Section 482 CrPC. Because the judgment text is brief, its raw term frequencies for *"criminal proceedings"* were lower than long, convoluted trial court records, causing BM25 to bury it at rank #14.

### 4.2 Semantic Failure Modes: Domain Drift & Inability to Discriminate Statutory Sections
1. **Civil vs. Criminal Conflation:**
   In Query Q003 (*"Section 498A cruelty and matrimonial disputes"*), `all-MiniLM-L6-v2` encoded the semantic affinity between *"cruelty"* and *"matrimonial disputes"* strongly, but could not distinguish between a criminal prosecution under Section 498A IPC and civil divorce proceedings under Section 13(1)(ia) of the Hindu Marriage Act. Consequently, it ranked `2023_INSC_433` (*Rakesh Raman v. Kavita*, a civil divorce ruling) as its #1 match over landmark criminal quashings.
2. **Missing Specific Statutory Codes:**
   Dense bi-encoders without token-level statutory pre-training frequently treat `"Section 498A"` as a generic alphanumeric string rather than a strict legal cause of action.

### 4.3 Why Hybrid RRF Resolves Both Failure Modes
Reciprocal Rank Fusion acts as a **mutual corroboration filter**:
- When BM25 surfaces a document due to term repetition that lacks semantic coherence, Semantic retrieval assigns it a very low rank (or excludes it). Its RRF score from the semantic channel is near zero.
- When Semantic retrieval drifts into conceptually related but statutorily irrelevant areas (such as civil cruelty), BM25 fails to find the statutory token (`"498A"`), denying it lexical score.
- Conversely, true landmark cases (such as *Priya Indoria*, *CBI v. Aryan Singh*, *Kaushal Kishor*, and *Dara Lakshmi Narayana*) match both the statutory language and the jurisprudential reasoning. Consequently, they achieve strong ranks in **both** lists, and their summed reciprocal ranks ($\frac{1}{60 + r_1} + \frac{1}{60 + r_2}$) catapult them to the top 5.

---

## 5. System Overlap & Hybrid Composition Analysis

### 5.1 Rank Overlap (Jaccard Similarity)
We evaluated the Jaccard similarity of retrieved sets between systems at top 5 and top 10:

| Query ID | Jaccard(BM25, Semantic) @ 5 | Jaccard(BM25, Semantic) @ 10 | Jaccard(BM25, Hybrid) @ 10 | Jaccard(Semantic, Hybrid) @ 10 |
| :--- | :---: | :---: | :---: | :---: |
| **Q001** | 0.2500 | 0.2500 | 0.5385 | 0.4286 |
| **Q002** | 0.2500 | 0.2500 | 0.5385 | 0.4286 |
| **Q003** | 0.0000 | 0.2500 | 0.4286 | 0.5385 |
| **Q004** | 0.0000 | 0.1111 | 0.2500 | 0.5385 |
| **Q005** | 0.0000 | 0.0526 | 0.4286 | 0.3333 |
| **Mean** | **0.1000** | **0.1827** | **0.4368** | **0.4535** |

**Key Finding:** BM25 and Semantic retrieval have remarkably low overlap (mean Jaccard@5 = 0.1000, Jaccard@10 = 0.1827). For Q003, Q004, and Q005, the two single systems share **zero documents** in their respective top-5 lists! This extreme orthogonality is the precise reason why RRF fusion yields a +120% improvement in Precision@5.

### 5.2 Origin Breakdown of Hybrid Top-10 Results
Tracking where the Hybrid top-10 documents originate reveals:
- **Mutual Hits (Retrieved by both BM25 & Semantic in top 10):** 30.0% (15/50 items)
- **BM25-Exclusive Hits (Promoted into Hybrid top 10):** 30.0% (15/50 items)
- **Semantic-Exclusive Hits (Promoted into Hybrid top 10):** 32.0% (16/50 items)
- **Deep Candidate Recoveries (Beyond top 10 in both, boosted by RRF):** 8.0% (4/50 items)

This demonstrates that Hybrid RRF does not simply mimic one system; it synthesizes evidence equally from both channels.

---

## 6. Case Diversification & Candidate Depth Analysis

In LawLingo, judgments often span multiple paragraphs/chunks. We audited the operational effect of case diversification (`diversify=True` vs `diversify=False`) across the 2,488 cases.

1. **Document-Mode Deduplication:** In document retrieval mode, the retriever aggregates all chunk matches to the judgment key via `max` score aggregation. As demonstrated by the empirical metrics in `retrieval_metrics.json`, `unique_cases_diversified` equals 10 across all benchmark queries, completely eliminating intra-case paragraph duplication.
2. **Chunk-Mode Safeguard:** In chunk retrieval mode, without diversification (`diversify=False`), up to 8 of the top 10 passages can originate from a single verbose judgment (e.g. `2023_INSC_4` or `2023_INSC_920`), displacing other relevant authorities. Enabling `diversify=True` with `max_per_case=1` ensures that each retrieved passage represents an independent Supreme Court precedent.

---

## 7. Latency & Production Resource Profiles

To evaluate operational feasibility, latencies were measured across 10 repeated warm runs per query:

| System | Mean Latency | Median Latency | Min Latency | Max Latency | P95 Latency | Std Dev |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **BM25Retriever** | 777.12 ms | 829.63 ms | 492.64 ms | 930.83 ms | 880.26 ms | 135.19 ms |
| **SemanticRetriever** | 747.06 ms | 737.23 ms | 720.91 ms | 810.61 ms | 788.53 ms | 20.22 ms |
| **HybridRetriever (RRF)** | 1,514.97 ms | 1,563.36 ms | 1,215.19 ms | 1,660.92 ms | 1,629.93 ms | 130.63 ms |

### Latency Profile Observations:
- **BM25 Overhead:** BM25 scoring over 70,711 chunks is fast (~80 ms), but grouping thousands of positive chunk hits by `document_key` and sorting best chunks in Python introduces ~700 ms overhead.
- **Semantic Overhead:** Query vector encoding via `SentenceTransformer` takes ~12 ms on CPU, matrix dot product takes ~25 ms, and document grouping takes ~710 ms.
- **Hybrid RRF Overhead:** Because Hybrid executes both candidate pipelines sequentially, its latency is the sum of both pipelines (~1.51 s).
- **Feasibility:** In an interactive legal research workflow, a 1.5-second latency for a multi-thousand case corpus is well within standard legal search SLA thresholds (typically <3.0 seconds) and delivers an overwhelming +120% precision gain.

---

## 8. Limitations & Methodological Disclosures

In compliance with strict research governance:
1. **Benchmark Size:** The quantitative ground truth consists of 35 curated pairs across 5 legal queries. While each pair is deeply annotated with legal reasoning and balanced positive/negative controls, statistical variance would benefit from expanding the benchmark to 50+ queries covering civil, taxation, labor, and commercial law.
2. **Corpus Window:** The indexed corpus covers judgments from 2023 through 2025 (2,488 judgments). Historical landmark precedents prior to 2023 (e.g. *Maneka Gandhi*, *K.S. Puttaswamy*, *Arnesh Kumar*) are cited within these judgments, but their primary full-text files are outside the current 3-year corpus.
3. **No Ranking Modifications:** Ranking logic was kept completely static during this evaluation. No weights were tuned on test queries.

---

## 9. Final Evidence-Based Architecture Recommendations

### 9.1 Primary Recommendation: Standardize on `HybridRetriever` (RRF $k=60$)
The empirical evidence is definitive:
- **Precision@5 improves from 0.4000 to 0.8800 (+120.0%).**
- **Recall@10 reaches 1.0000 (100% recall of relevant precedents).**
- **MRR@10 achieves 1.0000 (every benchmark query has a relevant precedent at rank #1).**
- **nDCG@10 increases from ~0.64 to 0.9755 (+52.4%).**

Neither BM25 nor dense semantic retrieval is adequate on its own for Indian legal research:
- BM25 fails when queries involve abstract constitutional principles or when statutory phrases are diluted across hundreds of non-precedential rulings.
- Dense semantic retrieval fails on precise alphanumeric statutory codes and cannot differentiate civil matrimonial disputes from criminal matrimonial cruelty.
- Reciprocal Rank Fusion ($k=60$) perfectly synthesizes their complementary strengths with zero training overhead and zero hyperparameter overfitting.

### 9.2 Immediate Production Optimization Roadmap
1. **Vectorized Document Aggregation:** Refactor `_aggregate_document_results` in `bm25_retriever.py` and `semantic_retriever.py` using NumPy index arrays or Polars/Pandas categorical operations to reduce document grouping latency from ~700 ms to <100 ms, bringing total Hybrid latency below 350 ms.
2. **Parallel Candidate Execution:** Run BM25 and Semantic candidate retrieval concurrently using `ThreadPoolExecutor` or `asyncio`, reducing Hybrid latency by ~50%.
3. **Scale Benchmark Set:** Expand `data/evaluation/ground_truth_testset.csv` to 50 queries across all 12 Indian legal practice areas using the established annotation schema.

