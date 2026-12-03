# LawLingo: Viva Preparation Guide (75 Implementation-Specific Q&A)

Each question below includes a **concise direct answer** followed by a **technical explanation** grounded in LawLingo's actual codebase and verified metrics.

---

## Section A: Problem, Dataset & Corpus Preprocessing (Q1–Q15)

**Q1. What problem does LawLingo solve?**  
*Simple:* It helps legal researchers find relevant Supreme Court of India precedents and analyze long judgment PDFs automatically.  
*Technical:* LawLingo pairs a 100% LLM-free NLP retrieval & document intelligence pipeline over `2,488` SC judgments (`70,711` chunks) with an independent, corpus-validated 3-stage Gemini LLM pipeline.

**Q2. Where does the judgment corpus come from?**  
*Simple:* Public Supreme Court of India judgments from AWS Open Data (`2023–2025`).  
*Technical:* Metadata and PDFs are sourced from `s3://indian-supreme-court-judgments/` (`--no-sign-request`) and compiled into `data/processed/legal_chunks.parquet` and `source_lookup.parquet`.

**Q3. How many judgments and chunks are in the final corpus?**  
*Simple:* `2,488` unique judgments and `70,711` text chunks.  
*Technical:* `legal_chunks.parquet` stores `70,711` overlapping passage chunks with `document_key`, `page_start`, `page_end`, and metadata; `source_lookup.parquet` indexes all `2,488` judgments.

**Q4. Why did you chunk judgments instead of indexing whole PDFs?**  
*Simple:* Judgments are too long for transformer token limits and whole-document matching blurs specific issues.  
*Technical:* `all-MiniLM-L6-v2` has a short context window (`256`/`128` tokens in training, `512` max). Chunking enables passage-level BM25/SBERT scoring and exact page-referenced evidence extraction.

**Q5. How do you extract text from uploaded PDFs?**  
*Simple:* Using PyMuPDF (`pymupdf`).  
*Technical:* `POST /api/analyze/pdf` in `app/routers/analysis.py` opens uploaded bytes with `pymupdf.open(stream=..., filetype="pdf")` and extracts text page-by-page, preserving `page_number` provenance.

**Q6. What happens if a user uploads a non-PDF, corrupt PDF, or empty file?**  
*Simple:* The API rejects it cleanly with `HTTP 400`.  
*Technical:* Verified in `tests/test_phase9_e2e.py`: `.txt` extensions, corrupt byte streams, and `0`-byte PDFs raise `HTTPException(status_code=400)` without crashing the server.

**Q7. Why did you create `legal_tokenize()` instead of using standard whitespace splitting?**  
*Simple:* Standard tokenizers break legal citations and section numbers.  
*Technical:* `legal_tokenize()` (`src/retrieval/bm25_retriever.py`) normalizes Unicode (`NFKC`), converts `Section 498A` → `section_498a`, `Article 21` → `article_21`, `Order VII Rule 11` → `order_vii`/`rule_11`, and `2023 INSC 30` → `2023_insc_30` while emitting sub-tokens.

**Q8. Why emit both compound tokens (`section_498a`) and sub-tokens (`section`, `498a`)?**  
*Simple:* So both exact statutory queries and partial queries match.  
*Technical:* Compound tokens boost precision when a user specifies `Section 498A`, while sub-tokens preserve recall if a document writes `498A` or `Section` separately.

**Q9. What datasets were used to train LegalNER and Rhetorical Roles?**  
*Simple:* Human-annotated Indian court datasets from OpenNyAI / SemEval 2023 Task 6.  
*Technical:* `SemEval 2023 Task 6B (InLegalNER)` (`10,384` paragraphs, `19,361` entities) and `Task 6A (InRhetoricalRoles)` (`31,876` sentences across `274` judgments).

**Q10. How did you prevent data leakage when splitting LegalNER and Rhetorical Roles?**  
*Simple:* By splitting at the document/judgment level, never sentence-by-sentence.  
*Technical:* `prepare_legaleval_datasets.py` groups LegalNER by `meta['source']` URL and Rhetorical Roles by judgment `id`, ensuring `0` document and `0` text overlap between train, val, and test.

**Q11. Why does `EVIDENCE` have 0 support in Rhetorical Role evaluation?**  
*Simple:* The OpenNyAI LegalEval dataset does not have a separate `EVIDENCE` label.  
*Technical:* OpenNyAI's 13-class taxonomy folds evidentiary statements into `FAC` and `ANALYSIS`, so mapping to LawLingo's 7-class schema leaves `EVIDENCE` with `0` test instances.

**Q12. How did you prevent query leakage in precedent retrieval evaluation?**  
*Simple:* By keeping all pairs for a given query in only one split (train, val, or test).  
*Technical:* `similarity_pairs_expanded.parquet` (`50` queries, `174` pairs) is partitioned strictly by `query_id` (`30` train / `10` val / `10` test in Phase 7; `0` query overlap).

**Q13. What is `source_lookup.parquet` used for?**  
*Simple:* It is the master registry of all 2,488 valid Supreme Court judgments.  
*Technical:* It stores canonical `case_name`, `citation`, `decision_date`, `judgment_year`, `judge`, and `source_pdf_path`, powering `CorpusValidator` and Case Explorer.

**Q14. How do you handle `decision_date` vs. `query_date`?**  
*Simple:* If a user provides a query date, future cases are blocked.  
*Technical:* `temporal_and_enrichment.py` and `corpus_validator.py` filter out any judgment with `decision_date > query_date`, achieving `0` future-case leaks in `2023-12-31` tests.

**Q15. How are long documents (e.g., 60,000+ characters) handled in Document Intelligence?**  
*Simple:* They are processed safely without memory errors.  
*Technical:* `TextAnalysisRequest` caps input at `200,000` chars, paragraphs are bounded during inference, and `test_phase9_e2e.py` verifies `HTTP 200` on a `60,000`-char document.

---

## Section B: NLP Models, Training & Evaluation (Q16–Q35)

**Q16. Why do local transformer checkpoints use `all-MiniLM-L6-v2` instead of `law-ai/InLegalBERT`?**  
*Simple:* Because downloading and training the 534 MB `InLegalBERT` on local CPU was too slow/throttled, so we trained `MiniLM` locally and provided a Colab GPU notebook for `InLegalBERT`.  
*Technical:* Unauthenticated Hugging Face CDN throttled the 534 MB `law-ai/InLegalBERT` binary, and CPU training on 25k+ sentences is prohibitive. We trained `all-MiniLM-L6-v2` (22M params, 6 layers) locally, documented this honestly in `model_metadata.json`, and provide `notebooks/train_inlegalbert_colab.ipynb`.

**Q17. What happened to the earlier `0%` LegalNER F1 and `100%` classical baseline scores?**  
*Simple:* Early tiny fixtures had only 12–28 sentences, causing underfitting in NER and memorization in baselines.  
*Technical:* Replacing tiny fixtures with `10,384` LegalEval NER paragraphs, fixing BIO span alignment (`199/199` round-trip) and `[CLS]`/`[SEP]`/`PAD` masking raised NER Micro-F1 from `0.0000` to `0.6201`, while evaluating baselines on `2,890` unseen sentences yielded realistic `63.46%`–`64.36%` accuracy.

**Q18. What is BIO tagging in LegalNER?**  
*Simple:* A labeling scheme marking the Beginning, Inside, and Outside of each entity span.  
*Technical:* `convert_spans_to_bio()` in `src/annotation/ner_bio_converter.py` maps character offsets to `B-<TYPE>`, `I-<TYPE>`, or `O` token labels for `AutoModelForTokenClassification`.

**Q19. Why did you use `sqrt` class weights in LegalNER and Rhetorical Role training?**  
*Simple:* To help rare legal classes without destabilizing training.  
*Technical:* Legal datasets are heavily imbalanced (e.g., `REASONING=1,241` vs. `ISSUES=51`). Square-root inverse frequency weighting (`class_weight_mode="sqrt"`) boosts minority-class recall without exploding gradients.

**Q20. What are the final LegalNER test metrics?**  
*Simple:* `0.6201` Micro-F1 and `0.6254` Macro-F1 on `949` held-out paragraphs (`1,876` entities).  
*Technical:* Precision is `0.5161` and Recall is `0.7767`, more than doubling the `HeuristicLegalNERBaseline` (`0.2395` Micro-F1). Best classes: `DATE` (`0.8317`) and `PERSON` (`0.7813`).

**Q21. Why did `ORGANIZATION` and `CASE_CITATION` score lower in LegalNER (`0.30` and `0.41` F1)?**  
*Simple:* Organization names and long multi-token case citations are boundary-ambiguous.  
*Technical:* Multi-word Indian tribunal names and nested reporter strings (`(2023) 4 SCC 123`) frequently suffer partial-span boundary mismatches under strict exact-span evaluation.

**Q22. Which models did you compare for Rhetorical Role classification?**  
*Simple:* TF-IDF + Naive Bayes, TF-IDF + Logistic Regression, and fine-tuned `all-MiniLM-L6-v2`.  
*Technical:* On `2,890` test sentences (`30` unseen judgments), `all-MiniLM-L6-v2` achieved `67.16%` Accuracy / `0.6460` Macro-F1, beating TF-IDF+LR (`63.46%` / `0.6020`) and TF-IDF+NB (`64.36%` / `0.5184`).

**Q23. Why did TF-IDF + Naive Bayes have higher accuracy (`64.36%`) than Logistic Regression (`63.46%`) yet much lower Macro-F1 (`0.5184` vs `0.6020`)?**  
*Simple:* Naive Bayes favored the largest classes (`REASONING`) and missed minority classes (`ISSUES`, `ARGUMENTS`).  
*Technical:* `LogisticRegression` used `class_weight="balanced"`, boosting `ISSUES` F1 to `0.7000` (vs. NB `0.3226`), whereas NB's priors favored majority `REASONING` (`0.8630` recall).

**Q24. How does the `all-MiniLM-L6-v2` training curve behave across 3 epochs?**  
*Simple:* Both training and validation loss decrease steadily with no overfitting.  
*Technical:* For NER, train loss drops `1.2411 → 0.3432 → 0.2482` and val F1 rises `0.5567 → 0.6576 → 0.6692`. For RR, train loss drops `1.5589 → 1.1004 → 0.9212` and val Macro-F1 rises `0.4730 → 0.5768 → 0.6523`.

**Q25. How does extractive summarization work without an LLM?**  
*Simple:* It picks the highest-scoring sentences based on their rhetorical role and legal keywords.  
*Technical:* `_extractive_legal_summary()` in `app/routers/analysis.py` weights sentences by role (`ISSUES=1.4`, `DECISION=1.35`, `REASONING=1.25`, `FACTS=1.1`, `PROCEDURAL=0.6`), statutory cues (`section`, `article`, `held`), and normalized length.

**Q26. How does relation extraction work in Document Intelligence?**  
*Simple:* It links extracted courts, statutes, sections, persons, and cited precedents into triples.  
*Technical:* `_extract_legal_relations()` builds up to 20 `(subject, relation, object)` triples such as `INTERPRETS_STATUTE`, `CONTAINS_PROVISION`, and `ASSOCIATED_WITH_PRECEDENT`.

**Q27. What NLP features are exposed in the NLP Laboratory?**  
*Simple:* Tokenization, lemmatization, POS tags, dependency parsing, `legal_tokenize`, LegalNER, Rhetorical Roles, and 384-d embeddings.  
*Technical:* `POST /api/nlp/lab` runs `spaCy` (`en_core_web_sm`) for `pos_`, `tag_`, `dep_`, `lemma_`, alongside `legal_tokenize()`, NER, RR probability distributions, and `all-MiniLM-L6-v2` 384-d vectors.

**Q28. What is `spaCy` used for vs. your custom models?**  
*Simple:* `spaCy` handles general linguistic analysis (POS, lemmas, dependencies); custom fine-tuned models handle LegalNER and Rhetorical Roles.  
*Technical:* Standard `en_core_web_sm` is not trained on Indian statutory citations or rhetorical roles, so LawLingo uses `spaCy` strictly for morphological/syntactic inspection in the NLP Lab.

**Q29. How is citation extraction implemented?**  
*Simple:* Regex pattern matching, normalization, and intra-corpus lookup.  
*Technical:* `src/citation/patterns.py` and `extractor.py` detect `INSC`, `SCC`, `AIR`, and `SCR` citations; `matcher.py` resolves them against `source_lookup.parquet` to build the directed Citation Network.

**Q30. What is `Cohen's Kappa` / Inter-Annotator Agreement in `src/annotation/`?**  
*Simple:* A metric measuring how consistently two human annotators label the same legal text.  
*Technical:* `src/annotation/agreement.py` and `adjudication.py` support Label Studio export/validation and IAA calculation for pilot annotation workflows.

**Q31. Why did you keep `models/*_inlegalbert` folder names if they hold MiniLM weights?**  
*Simple:* To avoid breaking existing scripts and tests while being transparent in metadata.  
*Technical:* Legacy paths are preserved for backward compatibility, `model_metadata.json` explicitly records `sentence-transformers/all-MiniLM-L6-v2` (384-d, 6 layers), and `models/*_minilm` canonical aliases are provided.

**Q32. How fast is local NLP model loading at server startup?**  
*Simple:* About `1.25` seconds offline.  
*Technical:* With `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1`, `BackendEngine` loads cached Hugging Face weights, BM25/SBERT indexes, and Parquet files without network calls.

**Q33. What is `max_length` for NER vs. Rhetorical Roles and why do they differ?**  
*Simple:* `256` tokens for NER paragraphs and `128` tokens for single RR sentences.  
*Technical:* NER operates on multi-sentence paragraphs (`10,384` paragraphs), whereas Rhetorical Roles classify individual sentences (`31,876` sentences), where `128` tokens suffices and halves CPU memory/compute.

**Q34. What is the difference between Micro-F1 and Macro-F1?**  
*Simple:* Micro-F1 weights every entity/sample equally; Macro-F1 averages F1 equally across all classes.  
*Technical:* Macro-F1 penalizes poor performance on rare classes (`ISSUES`, `ARGUMENTS`, `ORGANIZATION`), whereas Micro-F1 reflects overall corpus-level accuracy/entity F1.

**Q35. How do you inspect class confusions in Rhetorical Roles?**  
*Simple:* Using the interactive confusion matrix on the Model Training dashboard page.  
*Technical:* `rhetorical_evaluation.json` stores the 7×7 confusion matrix; the main confusion occurs between `FACTS` and `REASONING` when judges summarize factual background inside analytical paragraphs.

---

## Section C: Precedent Retrieval, RRF, Reranking & Research Innovation (Q36–Q55)

**Q36. What are the 7 LLM-free NLP retrieval methods in LawLingo?**  
*Simple:* BoW, TF-IDF, BM25, SBERT, BM25+SBERT+RRF, Supervised LR Reranker, and RR + Entity Hybrid.  
*Technical:* Exposed via `POST /api/nlp/search` with `method` in `{bow, tfidf, bm25, sbert, rrf, supervised_reranker, rr_entity_hybrid}`.

**Q37. Why does BM25 outperform BoW and TF-IDF?**  
*Simple:* BM25 saturates repeated words and normalizes for chunk length.  
*Technical:* On held-out test (`Phase 7`), BM25 (`NDCG@10=0.1633`) beats TF-IDF (`0.1219`) and BoW (`0.0506`) because Okapi BM25 applies `k1` term-frequency saturation and `b` document-length normalization.

**Q38. Why does SBERT beat BM25 on semantic queries?**  
*Simple:* SBERT matches meaning even when exact words differ.  
*Technical:* `all-MiniLM-L6-v2` encodes chunks into 384-d dense vectors, capturing doctrinal paraphrases (e.g., `Q035` DNA paternity/privacy) and lifting `NDCG@10` from `0.1633` (BM25) to `0.1929` (SBERT).

**Q39. How does Reciprocal Rank Fusion (RRF) combine BM25 and SBERT?**  
*Simple:* It merges their rank lists using `1 / (k + rank)` without needing score normalization.  
*Technical:* `HybridRetriever` (`src/retrieval/hybrid_retriever.py`) computes `sum(1 / (60 + rank_i))` across BM25 and SBERT chunk rankings, achieving `NDCG@10=0.2116` (higher than either alone).

**Q40. What features does the Supervised Logistic Regression Reranker use?**  
*Simple:* Seven lexical, semantic, fusion, and statutory overlap features.  
*Technical:* `bm25_score_norm`, `semantic_score`, `rrf_score_norm`, `lexical_jaccard`, `section_overlap`, `statute_overlap`, and `rhetorical_weight`, standardized with `StandardScaler`.

**Q41. Why did the Supervised LR Reranker achieve `0.8000` Test AUC pairwise yet underperform RRF on `@5` ranking (`0.1200` vs `0.1400`)?**  
*Simple:* It was trained on only 116 pairs, so its linear weights over-fit to surface word overlap.  
*Technical:* `lexical_jaccard` received a large positive weight (`+1.3966`) while `statute_overlap` got `-0.3594`, helping binary pair classification (`0.8000` AUC) but hurting top-5 ranking when relevant cases used synonyms.

**Q42. What is LawLingo's proposed research innovation?**  
*Simple:* Weighting retrieval passages by their rhetorical role (`ISSUES`, `REASONING`, `DECISION`) rather than treating all text equally.  
*Technical:* `EntityRRHybridRetriever` (`src/retrieval/entity_rr_hybrid_retriever.py`) multiplies passage scores by role weights (`ISSUES=1.35`, `REASONING=1.30`, `DECISION=1.20`, `FACTS=1.10`, `PROCEDURAL=0.65`) and adds multi-passage support (`+0.15 * 2nd_best_passage`).

**Q43. What did your Phase 7 validation-only tuning discover about entity-overlap weights?**  
*Simple:* Setting the statutory keyword bonus to zero (`alpha_entity=0.0`) actually improved validation ranking!  
*Technical:* Grid search on the 10 validation queries showed untuned `(alpha=0.012, beta=0.015)` scored `Val NDCG@5 = 0.1861`, whereas `(0.0, 0.0)` (`RR-Only`) reached `0.2490` because raw statutory overlap over-promotes boilerplate cases citing common sections (`Section 482 CrPC`, `Article 226`).

**Q44. Did the tuned `RR + Entity Hybrid` (`RR-Only`) outperform all other NLP methods on held-out test?**  
*Simple:* Yes, on `MRR` (`0.2444`), `MAP` (`0.1615`), and `NDCG@10` (`0.2170`), while tying on `P@5`/`R@5`/`NDCG@5`.  
*Technical:* Across the 10 query-disjoint test queries (`Phase 7`), tuned `RR + Entity Hybrid` achieved the highest `MRR` (`0.2444` vs `0.2367` RRF), `MAP` (`0.1615` vs `0.1542`), and `NDCG@10` (`0.2170` vs `0.2116`).

**Q45. Why did you fix `eval_per_query` in Phase 7?**  
*Simple:* To prevent duplicate chunks from the same judgment from inflating `NDCG` above `1.0`.  
*Technical:* `scripts/run_phase7_validation.py` enforces strict `document_key` deduplication before computing `DCG`/`P@K`/`R@K`, guaranteeing mathematically valid `NDCG@K ≤ 1.0`.

**Q46. Why are `Precision@5` values around `0.14–0.18` even for strong retrievers?**  
*Simple:* Because our ground-truth test set only labels a few relevant cases per query out of 2,488 total cases.  
*Technical:* The 50-query benchmark averages `2.48` known relevant judgments per query. Under incomplete relevance judgments, unjudged relevant retrievals in top-5 are counted as non-relevant, bounding `P@5`.

**Q47. What is the latency difference between BoW/TF-IDF, BM25/SBERT, and RR+Entity Hybrid?**  
*Simple:* BoW/TF-IDF take ~17 ms, BM25/RRF ~215–223 ms, and RR+Entity Hybrid ~614 ms.  
*Technical:* `RR + Entity Hybrid` runs neural Rhetorical Role inference on top candidate passages, adding ~390 ms over RRF (`223 ms` → `614 ms`), which is still ~20×–68× faster than live LLM API calls.

**Q48. How do you ensure top-K results always contain unique judgments?**  
*Simple:* By aggregating chunk scores per `document_key` and deduplicating before returning top-K.  
*Technical:* Every retriever groups chunks by `document_key`, keeps the best/multi-passage score, and returns `K` distinct judgments.

**Q49. What evidence is returned with each retrieved precedent?**  
*Simple:* Relevance score, matched legal issues, statutes/sections, supporting passages with page numbers, and verified citations.  
*Technical:* `temporal_and_enrichment.py` attaches `matched_legal_issues`, `matched_statutes`, `matched_sections`, `supporting_passages` (`page_start`, `page_end`, `rhetorical_role`), and `verified_citations`.

**Q50. What is Jaccard overlap in `/api/compare`?**  
*Simple:* It measures how many top-K judgments are shared between the NLP and LLM result lists.  
*Technical:* `|NLP_docs ∩ LLM_docs| / |NLP_docs ∪ LLM_docs|`, which measured `0.7909` in the Phase 4 comparison.

---

## Section D: Independent LLM Pipeline, Backend, Frontend & Production (Q51–Q75)

**Q51. How is the LLM pipeline kept independent from the NLP reranker?**  
*Simple:* It never calls the trained LR reranker or the RR+Entity scorer.  
*Technical:* `LLMSearchPipeline` (`src/llm/pipeline.py`) executes its own 3 stages: Gemini query/structure extraction → corpus discovery + `CorpusValidator` → Gemini relevance scoring (`0.0–10.0`).

**Q52. How do you prevent the LLM from hallucinating fake case citations?**  
*Simple:* Every candidate returned or scored by the LLM is checked against `source_lookup.parquet`.  
*Technical:* `CorpusValidator` (`src/llm/corpus_validator.py`) rejects any `document_key` not present in the 2,488-judgment index (`hallucinated_keys_rejected`), achieving a `1.0000` corpus citation validity rate.

**Q53. Which LLM provider and model are configured?**  
*Simple:* Google Gemini (`gemini-3-flash-preview`), configured via `.env`.  
*Technical:* `src/llm/client.py` reads `LLM_PROVIDER` and `GEMINI_API_KEY` from environment variables (`.env` is gitignored; `0` hardcoded keys).

**Q54. How does LawLingo handle Gemini rate limits (`429`) or missing API keys?**  
*Simple:* It retries with exponential backoff and then falls back cleanly to deterministic offline mode, labeling the result clearly.  
*Technical:* `client.py` retries transient `429`/`503` errors; if exhausted or unconfigured, it degrades to `offline_fallback` or `partial_live_with_fallback` and never mislabels fallback outputs as `live_llm`.

**Q55. What happened with Gemini quota during Phase 7 validation?**  
*Simple:* The free-tier daily limit (`20 requests/day`) ran out after 2 full queries.  
*Technical:* Phase 7 recorded `N=2` `live_llm` queries (`9,556` tokens, `P@5=0.6000`) and `N=8` `offline_fallback` queries, demonstrating strict mode separation in `ResearchEvaluationPage.jsx`.

**Q56. Why did the live LLM pipeline take ~42 seconds/query in Phase 4 vs. ~0.22 seconds for NLP?**  
*Simple:* Multiple network round-trips to the Gemini API plus retry/timeout waits.  
*Technical:* Each query requires Stage 1 + Stage 3 LLM calls (`12.6s–42.2s` mean latency including transient timeouts), whereas local NLP runs in-memory in `223–614 ms`.

**Q57. Why are LLM jobs asynchronous in the FastAPI backend?**  
*Simple:* So slow LLM API calls don't block the web UI or time out HTTP requests.  
*Technical:* `app/services.py` uses a `ThreadPoolExecutor` (`POST /api/llm/jobs` → `GET /api/llm/jobs/{job_id}`) with progress percentages and soft timeout warnings.

**Q58. How does backend caching improve dashboard performance?**  
*Simple:* Repeated searches and metadata endpoints are served from memory in milliseconds.  
*Technical:* `BackendEngine` uses a thread-safe `TTLCache` (bounded 128 entries) for `/api/nlp/search` and 600s TTL caching (`meta:models`, `meta:benchmarks`, `meta:datasets_stats`) in `app/routers/metadata.py`.

**Q59. How is the FastAPI backend structured?**  
*Simple:* One `BackendEngine` service layer and three clean routers (`retrieval`, `analysis`, `metadata`).  
*Technical:* `app/main.py` mounts `app/routers/retrieval.py`, `analysis.py`, and `metadata.py`, plus serves the compiled React SPA from `frontend/dist/`.

**Q60. What are the 8 pages in the React dashboard?**  
*Simple:* Overview, Precedent Search, Document Intelligence, NLP Laboratory, Model Training, Research & Evaluation, Citation Network, and Case Explorer.  
*Technical:* Implemented under `frontend/src/pages/` using React 18, Tailwind CSS, Recharts 3, and a unified API client (`frontend/src/api/client.js`).

**Q61. How can a presenter demo PDF analysis quickly without hunting for a file?**  
*Simple:* Using the 1-click authentic judgment PDF demo buttons on Document Intelligence.  
*Technical:* `/api/demo/analyze-sample/{doc_key}` runs live PyMuPDF + LegalNER + RR analysis on authentic corpus PDFs (`2023_INSC_1004.pdf`, `2023_INSC_1008.pdf`).

**Q62. How does the Citation Network page work?**  
*Simple:* It renders an interactive clickable graph of which Supreme Court cases cite each other.  
*Technical:* `GET /api/citations/network` returns `nodes` and directed `edges` built from intra-corpus citation matching, rendered as an interactive SVG radial graph in `CitationNetworkPage.jsx`.

**Q63. How was the frontend verified visually?**  
*Simple:* With Playwright headless Chrome across all 8 desktop pages and mobile (`390×844`).  
*Technical:* Phase 8 Playwright audit verified `0` console errors, `0` page errors, `0` HTTP errors, and `horizontalOverflow=false` across all 8 desktop views and mobile drawer navigation.

**Q64. How many automated tests does LawLingo have?**  
*Simple:* `149` passing tests.  
*Technical:* `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python3 -m unittest discover tests` ran `149` tests in `58.875s` with `OK` (`0` failures, `0` skips).

**Q65. What does `test_phase9_e2e.py` test?**  
*Simple:* Full PDF-to-search user journeys, invalid inputs, long documents, and LLM error handling.  
*Technical:* It verifies PyMuPDF upload → `rr_entity_hybrid` search → `/api/compare`, `400` on corrupt/empty/non-PDFs and empty queries, `200` on 60k-char docs, and mocked `429`/`404` fallback modes.

**Q66. Why do we pass `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1` on startup?**  
*Simple:* So Hugging Face loads cached local models immediately without checking the internet.  
*Technical:* Prevents startup hangs or CDN throttling after a computer restart, enabling `1.25s` `BackendEngine` initialization.

**Q67. How are API keys protected for GitHub submission?**  
*Simple:* Stored only in `.env` (gitignored), with `.env.example` as a template.  
*Technical:* Phase 9 secret scan (`rg -n "AIza|sk-...|gsk_..."`) confirmed `NO_HARDCODED_KEYS_FOUND` across all source, script, frontend, and test files.

**Q68. What if someone clones the repo without `GEMINI_API_KEY`?**  
*Simple:* Everything still works—all 7 NLP methods, PDF analysis, and offline LLM fallback run out of the box.  
*Technical:* `LLMSearchPipeline` detects the missing key and sets `execution_mode="offline_fallback"` transparently.

**Q69. What is the single command to launch the full app?**  
*Simple:* `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uvicorn app.main:app --host 127.0.0.1 --port 8000`  
*Technical:* Serves both the FastAPI REST API (`/docs`) and the production Vite React bundle (`http://127.0.0.1:8000`) in one process.

**Q70. How would you upgrade the local `MiniLM` models to full `law-ai/InLegalBERT`?**  
*Simple:* Run the provided Colab GPU notebook and drop the saved checkpoints into `models/`.  
*Technical:* Execute `notebooks/train_inlegalbert_colab.ipynb` on a T4/A100 GPU across all `25,418` RR sentences and `8,041` NER paragraphs, then point `model_metadata.json` to the 110M-parameter weights.

**Q71. How would you improve the Supervised LR Reranker in future work?**  
*Simple:* Collect more training pairs and use a cross-encoder or regularized non-linear ranker.  
*Technical:* Expanding beyond `116` training pairs and tuning regularization or fine-tuning a cross-encoder on `(query, passage)` pairs would reduce over-reliance on `lexical_jaccard` (`+1.3966`).

**Q72. Why does the frontend display `live_llm`, `partial_live_with_fallback`, and `offline_fallback` badges?**  
*Simple:* For scientific honesty—so fallback results are never mistaken for live Gemini reasoning.  
*Technical:* `StatusBadge.jsx` and `llm_execution_history.jsonl` track per-query execution mode, ensuring transparent evaluation.

**Q73. What is the difference between `Document Intelligence` and `Case Explorer`?**  
*Simple:* Document Intelligence analyzes any uploaded PDF/text with NER and Rhetorical Roles; Case Explorer browses the 2,488-judgment corpus.  
*Technical:* Document Intelligence hits `/api/analyze/pdf` or `/api/analyze/text`, while Case Explorer queries `/api/cases` over `source_lookup.parquet`.

**Q74. Why did `bm25_retriever.py` include `create_snippet()`?**  
*Simple:* To generate clean, readable passage excerpts without altering original judgment text.  
*Technical:* Normalizes whitespace and breaks at word boundaries (`max_chars=350`) so UI cards show intact words while preserving exact source provenance.

**Q75. What is the single biggest research takeaway from LawLingo?**  
*Simple:* Domain-aware rhetorical-role weighting beats naive statutory keyword boosting, and strict corpus validation eliminates LLM citation hallucinations.  
*Technical:* Validation-only tuning proved `alpha_entity=0.0` (`RR-Only`) lifts `Val NDCG@5` (`0.1861 → 0.2490`) and test `MRR` (`0.2444`), while `CorpusValidator` guarantees `1.0000` citation validity.
