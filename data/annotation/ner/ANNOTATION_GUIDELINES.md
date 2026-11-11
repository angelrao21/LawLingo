# LawLingo Legal Named Entity Recognition (LegalNER) Annotation Guidelines

**Version**: 1.0.0  
**Domain**: Indian Supreme Court Judgments (2023–2025)  
**Target Encoders**: `law-ai/InLegalBERT` and legal transformer baselines  
**Annotation Tagging Scheme**: Flat Named Entity Recognition with subsequent `B-I-O` conversion via Fast Tokenizer.

---

## 1. Overview and Core Principles

The LawLingo LegalNER task identifies key domain-specific legal entities within Indian Supreme Court texts. Annotators must strictly preserve exact character offsets such that:
$$\text{text}[\text{start}:\text{end}] == \text{entity\_text}$$

### 1.1 Fundamental Rules
1. **Never Assume Heuristics are Ground Truth**: The suggested spans in `suggested_spans` were generated via automated regular expressions. They frequently miss judge names, advocate names, abbreviations, and complex section citations. Annotators must review the full text, add missed entities, fix incorrect boundaries, and delete false positives.
2. **Flat (Non-Overlapping) Annotations**: If an entity could belong to nested concepts (e.g. `Delhi High Court`), tag the maximal domain-appropriate span (e.g. `COURT`, not `LOCATION` inside `COURT`). Do not output overlapping spans.
3. **Exact Punctuation Boundaries**:
   - Exclude trailing punctuation marks (periods, commas, semicolons, brackets) unless they are an intrinsic part of the entity name (e.g. `u/s. 302` or `(2023) 16 S.C.R. 872`).
   - In citations with parentheses, include the enclosing brackets if part of the official reporter citation: `(2014) 15 SCC 578`.
4. **Handling Line Breaks and OCR Artifacts**:
   - Judgments may contain line breaks within an entity (e.g. `Prevention of Corruption\nAct, 1988`). Span start and end must span the full text including the newline character so that slicing matches character-for-character.

---

## 2. Canonical Entity Taxonomy (8 Classes)

### 2.1 PERSON
* **Definition**: Real human individuals mentioned in the judgment, including judicial officers, advocates, litigants, appellants, respondents, accused, witnesses, and public figures.
* **Inclusion Criteria**:
  - Judges: `Justice C.T. Ravikumar`, `Sanjay Kumar`, `Dr. D.Y. Chandrachud`, `B.R. Gavai`
  - Advocates/Counsel: `Kapil Sibal`, `Tushar Mehta`, `Mukesh Kumar`, `A.N. Venugopala Gowda`
  - Parties to the suit: `Moturu Nalini Kanth`, `Gainedi Kaliprasad`, `Ashutosh Samanta`
  - Witnesses / Deceased / Accused: `Haji Aziz`, `V. Subba Rao`
* **Boundary Rules**:
  - **Exclude honorific titles and general designations**: Do NOT include `Hon'ble`, `Mr.`, `Ms.`, `Shri`, `Smt.`, `Dr.`, `Advocate`, `Senior Advocate`, `Learned Counsel`.
  - **Include judicial titles when tightly bound**: Include `Justice [Name]` (e.g. `Justice Chandrachud`) or annotate just the proper name `Chandrachud`. Follow standard convention: if written as `Justice Sanjay Kumar`, annotate `Justice Sanjay Kumar` as `PERSON`.
  - **Exclude procedural appendages**: Do NOT include `(Dead, through LRs.)`, `(Appellant)`, `(Respondent)`.
* **Examples**:
  - *Positive*: `"issued by [Justice Ravikumar]"` $\to$ `PERSON: Justice Ravikumar`
  - *Positive*: `"argued by [Kapil Sibal], learned Senior Counsel"` $\to$ `PERSON: Kapil Sibal`
  - *Negative*: `"[Learned Senior Counsel Kapil Sibal]"` $\to$ `Learned Senior Counsel` is NOT part of the person name.

---

### 2.2 ORGANIZATION
* **Definition**: Institutional legal persons, government departments, statutory commissions, regulatory authorities, corporate entities, commercial banks, universities, and law enforcement agencies.
* **Inclusion Criteria**:
  - Law enforcement & investigative agencies: `Central Bureau of Investigation`, `Enforcement Directorate`, `State Police`
  - Government departments & ministries: `Ministry of Finance`, `Income Tax Department`, `Customs and Central Excise`
  - Statutory & regulatory bodies: `Securities and Exchange Board of India`, `Bar Council of India`, `National Green Tribunal Authority`, `Reserve Bank of India`
  - Corporations & banks: `State Bank of India`, `Tata Motors Ltd.`, `Life Insurance Corporation of India`
  - Academic & professional bodies: `Delhi University`, `Medical Council of India`
* **Exclusion Criteria**:
  - Courts and tribunals (use `COURT`).
  - Geographic entities (use `LOCATION`).
* **Examples**:
  - *Positive*: `"complaint filed by the [Enforcement Directorate]"` $\to$ `ORGANIZATION: Enforcement Directorate`
  - *Positive*: `"loan sanctioned by [State Bank of India]"` $\to$ `ORGANIZATION: State Bank of India`
  - *Negative*: `"[Supreme Court of India]"` $\to$ Tag as `COURT`, not `ORGANIZATION`.

---

### 2.3 LOCATION
* **Definition**: Specific geographical jurisdictions, countries, states, union territories, districts, cities, towns, and villages.
* **Inclusion Criteria**:
  - States & territories: `Andhra Pradesh`, `Maharashtra`, `State of Gujarat`, `Delhi`
  - Districts & cities: `Guntur District`, `Mumbai`, `New Delhi`, `Hyderabad`
  - Countries & international jurisdictions: `United Kingdom`, `Singapore`, `India`
* **Boundary & Disambiguation Rules**:
  - In party names such as `"State of Andhra Pradesh"`, tag `State of Andhra Pradesh` as `ORGANIZATION` if acting as the litigant party, or `LOCATION` when referring strictly to territory/jurisdiction. Standard rule: territorial references $\to$ `LOCATION`.
  - When part of a court title (`High Court of Judicature at Madras`), the whole phrase is `COURT`. Do not annotate `Madras` separately inside the court name.
* **Examples**:
  - *Positive*: `"accused was arrested in [Guntur District]"` $\to$ `LOCATION: Guntur District`
  - *Positive*: `"appeals originating from the state of [Maharashtra]"` $\to$ `LOCATION: Maharashtra`

---

### 2.4 COURT
* **Definition**: Judicial bodies, benches, and adjudicatory tribunals empowered to hear appeals and enter judgments.
* **Inclusion Criteria**:
  - Apex Court: `Supreme Court of India`, `Supreme Court`, `this Court` (when capitalized referring to the Supreme Court), `Apex Court`
  - High Courts: `High Court of Judicature at Madras`, `Delhi High Court`, `Andhra Pradesh High Court`, `High Court`
  - Subordinate/District Courts: `Trial Court`, `Sessions Court`, `Court of Additional Sessions Judge`, `Chief Judicial Magistrate Court`
  - Quasi-judicial & appellate tribunals: `National Company Law Appellate Tribunal`, `Income Tax Appellate Tribunal`, `Central Administrative Tribunal`
* **Boundary Rules**:
  - Include the complete judicial designation: `High Court of Andhra Pradesh`, `Trial Court`.
  - Do not include bench markers like `[Paras 35, 46]` or judge initials.
* **Examples**:
  - *Positive*: `"appealed against the judgment of the [High Court of Delhi]"` $\to$ `COURT: High Court of Delhi`
  - *Positive*: `"finding recorded by the [Trial Court]"` $\to$ `COURT: Trial Court`

---

### 2.5 STATUTE
* **Definition**: Formal primary and secondary legislation, Acts of Parliament, state legislative acts, statutory codes, constitutions, ordinances, and enacted statutory rules.
* **Inclusion Criteria**:
  - Enacted Acts: `Prevention of Corruption Act, 1988`, `Prevention of Money Laundering Act, 2002`, `Arbitration and Conciliation Act, 1996`
  - Major Codes: `Indian Penal Code, 1860`, `Code of Criminal Procedure, 1973`, `Code of Civil Procedure, 1908`
  - Constitutional Enactments: `Constitution of India`
  - Enacted Rules: `Supreme Court Rules, 2013`, `Central Civil Services Rules, 1965`
  - Standard Act Abbreviations: `IPC`, `CrPC`, `CPC`, `PMLA`, `UAPA`, `NI Act`
* **Boundary Rules**:
  - Include the year of the Act if mentioned as part of the official title (`Prevention of Corruption Act, 1988`). Do not tag the year `1988` separately as `DATE`.
  - Do not include the preceding preposition `"under the [Indian Penal Code]"` $\to$ do not include `under the`.
* **Examples**:
  - *Positive*: `"offence punishable under the [Indian Penal Code, 1860]"` $\to$ `STATUTE: Indian Penal Code, 1860`
  - *Positive*: `"charge framed under [PMLA]"` $\to$ `STATUTE: PMLA`
  - *Positive*: `"rights enshrined in the [Constitution of India]"` $\to$ `STATUTE: Constitution of India`

---

### 2.6 SECTION
* **Definition**: Specific statutory provisions, sections, sub-sections, constitutional articles, clauses, and procedural orders/rules.
* **Inclusion Criteria**:
  - Sections: `Section 302`, `Section 120B`, `Section 13(2)`, `Section 13(1)(d)`, `Section 482`
  - Short forms: `u/s. 302`, `s. 420`, `ss. 465, 467, 468, 471`
  - Constitutional Articles: `Article 21`, `Article 39A`, `Article 226`, `Article 32`, `Art. 136`
  - Procedural Rules & Orders: `Order VII Rule 11`, `Order XXXIX Rules 1 and 2`, `Rule 9(2)`
* **Boundary Rules**:
  - Include the prefix: `Section 302`, `Article 21`, `Order VII Rule 11`.
  - When written as `u/s. 302`, include `u/s. 302` or `Section 302` consistently. Prefer including the prefix `u/s.` if that forms the token boundary.
  - In composite listings like `ss. 420, 465, 467`, annotate the entire coordinated section group or individual sections. Standard convention: annotate `ss. 420, 465, 467` as a single span or annotate `420`, `465`, `467` individually. In LawLingo, annotate the continuous span `ss. 420, 465, 467` as `SECTION`.
* **Examples**:
  - *Positive*: `"liberty protected under [Article 21]"` $\to$ `SECTION: Article 21`
  - *Positive*: `"application filed under [Order VII Rule 11] of CPC"` $\to$ `SECTION: Order VII Rule 11`

---

### 2.7 CASE_CITATION
* **Definition**: Formal published reporter citations, neutral citations, and law journal references identifying prior case law precedents.
* **Inclusion Criteria**:
  - Supreme Court Neutral Citations: `2023 INSC 1004`, `2024 INSC 416`
  - Official Supreme Court Reports: `[2023] 16 S.C.R. 872`, `[2024] 2 S.C.R. 110`
  - Commercial Law Reporters: `(2014) 15 SCC 578`, `(2023) SCC OnLine SC 255`, `AIR 1967 SC 1643`, `(2005) 3 SCC 241`
* **Exclusion Criteria**:
  - Case names (e.g. `Ashutosh Samanta v. Ranjan Bala Dasi`): do NOT tag the full title as `CASE_CITATION`; annotate the parties inside as `PERSON` / `ORGANIZATION`.
  - Appeal registration numbers (e.g. `Civil Appeal No. 2435 of 2010`) are procedural docket numbers, not published citations.
* **Examples**:
  - *Positive*: `"relied upon the decision in [(2014) 15 SCC 578]"` $\to$ `CASE_CITATION: (2014) 15 SCC 578`
  - *Positive*: `"reported as [[2023] 16 S.C.R. 872]"` $\to$ `CASE_CITATION: [2023] 16 S.C.R. 872`

---

### 2.8 DATE
* **Definition**: Complete or specific calendar dates marking judgments, hearings, orders, FIR filings, or key factual milestones.
* **Inclusion Criteria**:
  - Complete dates: `NOVEMBER 20, 2023`, `20.11.2023`, `20th day of November, 2023`, `15th August 1947`
  - Specific months and years: `November 2023`, `January 2024`
* **Exclusion Criteria**:
  - Standalone statute enactment years (`Prevention of Corruption Act, 1988` $\to$ `1988` is part of `STATUTE`, not `DATE`).
  - Reporter volume years (`(2014) 15 SCC 578` $\to$ `(2014)` is part of `CASE_CITATION`, not `DATE`).
* **Examples**:
  - *Positive*: `"delivered on [NOVEMBER 20, 2023]"` $\to$ `DATE: NOVEMBER 20, 2023`
  - *Positive*: `"cause of action arose on [12.04.2019]"` $\to$ `DATE: 12.04.2019`
  - *Negative*: `"the Act of [1988]"` $\to$ Part of statute; exclude standalone tag.

---

## 3. Human Review Workflow

```mermaid
flowchart TD
    A["Raw Example / Sentence"] --> B{"Has Heuristic Suggestions?"}
    B -->|"Yes (PROVISIONAL)"| C["Load Suggested Spans in UI"]
    B -->|"No (UNLABELLED)"| D["Display Clean Unannotated Text"]
    C --> E["Human Annotator Review"]
    D --> E
    E --> F["Perform Review Actions:<br>1. Accept valid suggestions<br>2. Add missed entities (PERSON, ORG, etc.)<br>3. Correct span boundaries<br>4. Delete false positives"]
    F --> G["Set review_status & verified_entity_spans"]
    G --> H["Save Verified Record"]
```

### 3.1 Allowed Review Actions
1. **Accept Suggestion**: If a suggested span is 100% accurate, accept it into `verified_entity_spans`.
2. **Add Missed Entity**: Highlight unannotated text and select the proper label (`PERSON`, `ORGANIZATION`, `LOCATION`, `COURT`, `STATUTE`, `SECTION`, `CASE_CITATION`, `DATE`).
3. **Correct Boundary**: Adjust start and end offsets if the suggestion included extraneous punctuation or clipped prefixes.
4. **Delete False Positive**: Discard suggestions that do not meet entity criteria.
5. **Mark Reviewed Empty**: If a sentence has zero valid legal entities, set `verified_entity_spans = "[]"`, `verified_entity_count = 0`, and `review_status = "VERIFIED_EMPTY"`.

### 3.2 Review Status Enums
* `PENDING_REVIEW`: Task is unreviewed.
* `IN_REVIEW`: Annotator is actively working on the task.
* `ACCEPTED_AS_SUGGESTED`: All heuristic suggestions were 100% accurate; no additions/deletions needed.
* `CORRECTED_SPANS`: Span boundaries or labels were edited.
* `ADDED_NEW_ENTITIES`: Missing entities were annotated.
* `REJECTED_FALSE_POSITIVES`: False heuristic suggestions were deleted.
* `VERIFIED_EMPTY`: Sentence was inspected and confirmed to contain zero entities.
* `FLAGGED_FOR_ADJUDICATION`: Sentence is ambiguous, difficult, or marked for senior legal expert review.

---

## 4. Gold-Standard Test Set & Double-Annotation Protocol

To establish a benchmark for model evaluation and measure human inter-annotator agreement (IAA), a dedicated set of 500 test sentences has been prepared under `data/annotation/ner/ner_gold_test_double_annotation.parquet`.

### 4.1 Double-Annotation Setup
* Each gold test example is reviewed independently by **two legal annotators** (`annotator_1` and `annotator_2`) in a blind setting.
* Neither annotator sees the other's annotations during the initial review.
* If `annotator_1_spans == annotator_2_spans`, the example is automatically approved.
* If there is any discrepancy, an **Adjudicator** inspects both proposals and produces `adjudicated_spans`.

### 4.2 Inter-Annotator Agreement (IAA) Metrics
1. **Token-Level Cohen's Kappa ($\kappa$)**: Evaluates agreement on BIO token tags across annotators, adjusting for chance agreement. Target: $\kappa \ge 0.85$.
2. **Exact Span F1**: Precision, Recall, and F1 requiring exact boundary and label match between Annotator 1 and Annotator 2. Target: $F1 \ge 0.80$.
3. **Relaxed Span F1**: Requires token overlap with identical entity label.

---

## 5. Token Classification Conversion (Fast Tokenizers)

All reviewed annotations are converted into token-level BIO tags using Hugging Face Fast Tokenizers via `src/annotation/ner_bio_converter.py`:
- Special tokens (`[CLS]`, `[SEP]`, `<s>`, `</s>`, padding) are assigned `O` (or `-100` for loss computation).
- The first subword token of an entity span receives `B-<LABEL>`.
- Any subsequent subwords of the same span receive `I-<LABEL>`.
- Non-entity tokens receive `O`.
