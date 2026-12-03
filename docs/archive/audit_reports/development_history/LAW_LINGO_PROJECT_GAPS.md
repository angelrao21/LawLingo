# LawLingo — Project Gaps, Limitations & Technical Debt Analysis

> **Audience:** Senior software engineers, NLP researchers, and academic evaluators.  
> **Philosophy:** Absolute empirical honesty. We never pretend an experimental prototype is production-grade. Every limitation identified during system audits is documented with its root cause, impact, and remediation roadmap.

---

## 1. Summary of Identified Gaps

| Gap ID | Subsystem | Severity | Current Status | Description |
| :---: | :--- | :---: | :---: | :--- |
| **GAP-01** | Entity Intelligence | Medium | Identified in Audit | Proximity linker can convert non-constitutional sections into Articles (e.g. Section 482 CrPC $\to$ Article 482). |
| **GAP-02** | Rhetorical Role Model | Medium | Verified in Audit | Softmax output probabilities hover near uniform ($0.14 - 0.155$) due to minimal training slice (14 samples). |
| **GAP-03** | Frontend / UI | Low | Missing UI Route | PDF text extraction functions in the backend, but the web UI lacks a client-side file upload interface. |
| **GAP-04** | Ground Truth Annotations | High | Dataset Scarcity | The production corpus (2,488 cases) lacks full human gold annotations; only 5 cases exist in the controlled test split. |
| **GAP-05** | Citation Matching | Medium | Pattern Limitation | Square bracket variations (`[1971 (2) SCC 102]` vs `(1971) 2 SCC 102`) cause string match misses. |
| **GAP-06** | Repository Hygiene | Low | Legacy Scripts | Several earlier demo and evaluation scripts in `scripts/` are superseded by unified entrypoints. |

---

## 2. Deep Dive Into Each Gap

### GAP-01: Proximity Linker Section-to-Article Distortion
- **Technical Mechanism:**  
  In `src/intelligence/entity_intelligence.py`, `link_sections_to_statutes()` associates extracted sections with the nearest statute token in the text. When a judgment mentions `Section 482` and separately mentions the `Constitution of India` in close proximity, the heuristic links Section 482 to the Constitution and normalizes it as `"Article 482"`.
- **Jurisprudential Reality:**  
  The Constitution of India only contains **Articles 1 through 395**. Any section number $> 395$ (like Section 438, Section 482, Section 498A) cannot belong to the Constitution.
- **Impact:**  
  In queries involving Section 482 CrPC, the entity badges occasionally display `"Article 482"`.
- **Recommended Remediation:**  
  Add an integer guard in `link_sections_to_statutes()`:
  ```python
  sec_num = extract_integer(sec_text)
  if best_statute == "Constitution of India" and (sec_num is None or sec_num > 395):
      # Disallow constitutional article conversion for numbers outside 1-395
      best_statute = "Code of Criminal Procedure, 1973" if sec_num in [438, 482] else "Unspecified Act"
  ```

---

### GAP-02: Uncalibrated Rhetorical Role Probabilities
- **Technical Mechanism:**  
  In `models/rhetorical_roles_inlegalbert/best_tuned_checkpoint/`, the sequence classification head was fine-tuned for 5 epochs on a minimal pilot slice of 14 paragraphs. Output logits range narrowly between $-0.09$ and $+0.06$. Softmax over 7 classes yields near-uniform probabilities:
  $$\text{Softmax}(z)_i \approx \frac{1}{7} \approx 0.142857$$
  The argmax winning role barely edges ahead (e.g. $0.155$ vs $0.142$).
- **Impact:**  
  Almost all paragraphs are categorized into `PROCEDURAL` or `ARGUMENTS` by raw argmax. (LawLingo mitigates this during search by using query-aware keyword scoring to identify substantive *Ratio Decidendi* paragraphs).
- **Recommended Remediation:**  
  1. Annotate 500+ Indian Supreme Court judgments across the 7 canonical roles.
  2. Fine-tune InLegalBERT with temperature scaling ($\tau$) and focal loss to produce well-calibrated confidence scores.

---

### GAP-03: Web UI PDF Upload Feature
- **Current State:**  
  `src/preprocessing/extract_text.py` contains a fully functional PyMuPDF extraction routine (`extract_pdf_text()`) capable of extracting text page-by-page from PDFs. However, `app/main.py` has no `POST /api/upload-pdf` endpoint, and `frontend/` has no upload button.
- **Impact:**  
  Users can only query the pre-indexed 2,488 Supreme Court corpus; they cannot upload an external PDF from their desktop for ad-hoc indexing.
- **Recommended Remediation:**  
  1. Add `python-multipart` to `requirements.txt`.
  2. Implement `POST /api/judgment/upload` in `app/main.py` that saves the uploaded PDF to a temporary folder, calls `extract_pdf_text()`, embeds it with `MiniLM-L6-v2`, and runs hybrid matching.
  3. Add a drag-and-drop file uploader zone in the React frontend.

---

### GAP-04: Human Gold Annotation Scarcity on Production Corpus
- **Current State:**  
  The 2,488 Supreme Court judgments (over 70,000 passages) do not have comprehensive human-annotated gold labels. Only 5 judgments in `data/evaluation/ground_truth_testset.csv` and `data/training/verified/` have strictly verified human annotations.
- **Impact:**  
  Full production model evaluation cannot report macro-F1 across all 2,488 cases without human annotators. In accordance with strict NLP research integrity, the evaluation harness accurately reports:
  `NOT EVALUABLE (Production Corpus) — 0 Human Gold Labels Available`.
- **Recommended Remediation:**  
  Engage qualified legal researchers to complete a dual-annotator campaign using the existing Label Studio configuration in `data/annotation/label_studio/` until achieving an inter-annotator agreement of Cohen's $\kappa \ge 0.80$.

---

### GAP-05: Citation Bracket Convention Discrepancies
- **Current State:**  
  Different legal reporters use varying bracket styles:
  - Supreme Court Reports (SCR): `[2024] 9 S.C.R. 257`
  - Supreme Court Cases (SCC): `(2020) 9 SCC 471`
  - Neutral Citation: `2024 INSC 669`
  When a judgment text writes `[1971 (2) SCC 102]`, string matching against canonical `(1971) 2 SCC 102` fails exact equality tests.
- **Impact:**  
  Causes citation verification accuracy to drop to $66.34\%$ when strictly matching raw substrings.
- **Recommended Remediation:**  
  Strip all square brackets and parentheses prior to string equality checks in `src/citation/matcher.py`.

---

### GAP-06: Outdated & Legacy Files in Repository
- **Legacy Files Identified:**
  - `data/processed/preprocessed_demo/`: 3 demo files from September 2024 (superseded by `data/processed/preprocessed/`).
  - `scripts/demo_progress.py` & `scripts/demo_search_top5.py`: Superseded by `scripts/run_all_demo.py` and `app/main.py`.
  - `notebooks/`: Scaffolding directory with no active notebooks.
  - `dateutil/`: Local directory; date handling is natively managed by Python's standard library and regex in `src/citation/`.
- **Recommended Remediation:**  
  Archive legacy files into an `archive/` directory to keep the root repository clean.

