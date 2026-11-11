# LawLingo Rhetorical Role Classification Annotation Guidelines

**Version**: 1.0.0  
**Domain**: Indian Supreme Court Judgments (2023–2025)  
**Target Encoders**: `law-ai/InLegalBERT` & Transformer Baselines  
**Task Type**: Multi-Class Paragraph Sequence Classification  

---

## 1. Executive Summary & Paradigm Decision

Rhetorical Role Classification decomposes the discursive flow of legal judgments into functional semantic units. Indian Supreme Court decisions structure arguments, precedents, evidence, and determinations in characteristic narrative arcs.

### 1.1 Strict Single-Label Paradigm Decision (No Silent Mixing)
To ensure academic consistency and compatibility with standard transformer sequence classification heads (e.g. `AutoModelForSequenceClassification` with Cross-Entropy Loss):
1. **Primary Target Variable (`verified_primary_label`)**: Every paragraph must be assigned **exactly ONE mutually exclusive primary rhetorical role** from the 7 canonical classes:
   $$\{\text{FACTS}, \text{ISSUES}, \text{ARGUMENTS}, \text{EVIDENCE}, \text{REASONING}, \text{DECISION}, \text{PROCEDURAL}\}$$
   The primary label represents the **governing communicative purpose** of the paragraph (>50% of the content or its functional objective within the judgment).
2. **Auxiliary Secondary Context (`secondary_labels`)**: In transitional paragraphs where two roles blend (e.g., recounting a factual event while noting counsel's objection), annotators may record secondary roles in the `secondary_labels` array (e.g. `["ARGUMENTS"]`).
   * **Rule on Model Training**: Secondary labels are **strictly auxiliary metadata for human error analysis** and are **never mixed into the single-label training loss**, preventing label pollution.
3. **No Training on `UNKNOWN`**: The original `UNKNOWN` label represents unreviewed text. It is **never** a genuine training class. All `UNKNOWN` paragraphs must be assigned one of the 7 valid roles.
4. **Provisional Suggestions are Non-Binding**: Existing heuristic labels (`DECISION`: 33, `FACTS`: 1) derived from regex headers (`Held:`) are displayed strictly as hints. Annotators must independently evaluate and confirm or override them.

---

## 2. Canonical Rhetorical Roles Taxonomy (7 Classes)

```mermaid
flowchart LR
    A["Judgment Text"] --> P["PROCEDURAL<br>(Coram, docket, appearances)"]
    A --> F["FACTS<br>(Chronology, lower court history)"]
    A --> I["ISSUES<br>(Questions framed for decision)"]
    A --> AR["ARGUMENTS<br>(Submissions by counsel)"]
    A --> E["EVIDENCE<br>(Appraisal of testimony & documents)"]
    A --> R["REASONING<br>(Legal analysis, doctrines, ratio)"]
    A --> D["DECISION<br>(Operative ruling, decree, disposition)"]
```

---

### 2.1 FACTS
* **Definition**: Narrative description of the background events, transactions, disputes, chronology of facts, and lower trial court history that gave rise to the dispute before the appellate court.
* **Inclusion Criteria**:
  - The historical sequence of events leading to the filing of the suit/FIR.
  - Transactions between private parties (wills, contracts, conveyances, property partitions, marital disputes).
  - The procedural history in the lower courts (e.g., "The Trial Court dismissed the suit... The High Court reversed...").
* **Exclusion Criteria**:
  - Formal docket listings, judge bench names, or lawyer appearances (use `PROCEDURAL`).
  - Analysis of witness depositions or document authenticity (use `EVIDENCE`).
* **Positive Supreme Court Example**:
  > *"Suit filed by the appellant (then a minor) through his guardian claiming right and title over the properties of late ‘V’, who as per his claim had adopted him, under a registered Will. His case was that he was adopted by Venkubayamma on 18.04.1982 at Sri Sri Raghunadha Swamy Temple at Bhapur in Berhampur City, Ganjam District..."*  
  > $\to$ **FACTS** (Recounts the factual claims and adoption ceremony underpinning the title dispute).
* **Negative Counter-Example**:
  > *"CIVIL APPELLATE JURISDICTION: Civil Appeal No. 2435 of 2010. From the Judgment and Order dated 11.12.2006 of the High Court..."*  
  > $\to$ **NOT FACTS**. This is administrative filing metadata; tag as **PROCEDURAL**.

---

### 2.2 ISSUES
* **Definition**: The specific points of law, constitutional questions, or statutory interpretations explicitly framed by the court or contested by the parties for adjudication.
* **Inclusion Criteria**:
  - Sentences introduced by: *"The question that arises for consideration...", "The following points were framed for determination...", "Whether the High Court was justified in..."*.
  - Explicit numbering of legal questions: *(i) Whether Section 120B IPC applies... (ii) Whether sanction under Section 19 was mandatory...*
* **Exclusion Criteria**:
  - Factual questions raised by an appellant as part of their submissions without court framing (tag as `ARGUMENTS`).
* **Positive Supreme Court Example**:
  > *"Issue for consideration: Appellant was arrested on the fourth supplementary complaint filed u/ss.44, 45, Prevention of Money Laundering Act, 2002. High Court whether justified in dismissing the bail application of the appellant seeking bail in connection with the said Complaint Case bearing ECIR No. arising out of the FIR..."*  
  > $\to$ **ISSUES** (Explicitly frames the legal threshold for bail under PMLA).
* **Negative Counter-Example**:
  > *"Mr. Sibal, learned senior counsel, submitted that the question of sanction goes to the root of jurisdiction..."*  
  > $\to$ **NOT ISSUES**. Counsel's oral assertion is an **ARGUMENT**.

---

### 2.3 ARGUMENTS
* **Definition**: The submissions, contentions, legal theories, and propositions advanced by counsel for the petitioner/appellant, respondent, intervenors, or Attorney/Solicitor General.
* **Inclusion Criteria**:
  - Paragraphs beginning with: *"Mr. Kapil Sibal, learned Senior Counsel appearing for the appellant, contended that...", "On behalf of the State, it was submitted that...", "Learned counsel urged that the High Court overlooked..."*.
  - Summary of rival contentions of the parties before the Supreme Court.
* **Exclusion Criteria**:
  - The Court's assessment or endorsement of those arguments (tag as `REASONING`).
* **Positive Supreme Court Example**:
  > *"Learned Senior Counsel for the appellant vehemently argued that the High Court committed a manifest error of law in reversing the decree of the Trial Court. It was submitted that the attesting witness having been duly examined, the requirement of Section 68 of the Evidence Act stood fully satisfied, and the presumption of due execution arose..."*  
  > $\to$ **ARGUMENTS** (Relates counsel's formal submissions to the bench).
* **Negative Counter-Example**:
  > *"We find considerable merit in the submission of the appellant. In our considered view, Section 68 was erroneously interpreted by the High Court..."*  
  > $\to$ **NOT ARGUMENTS**. The court's adoption and evaluation constitutes **REASONING**.

---

### 2.4 EVIDENCE
* **Definition**: The qualitative and forensic assessment, credibility analysis, or critical examination of witness testimony (oral evidence) and material/documentary exhibits (exhibit evidence).
* **Inclusion Criteria**:
  - Examination of witnesses: PW-1, PW-2, DW-1, cross-examination consistency, interested witness analysis.
  - Documentary proof: examination of signatures on deeds, handwriting expert reports (FSL), medical post-mortem reports, ballistics.
  - Discussion of circumstantial chains, recovery panchnamas under Section 27 Evidence Act.
* **Exclusion Criteria**:
  - Merely citing a statute section in the abstract without examining case evidence (tag as `REASONING`).
* **Positive Supreme Court Example**:
  > *"Turning to the oral testimony of PW-2, who claimed to be familiar with the signature of the deceased testator, we note that he failed to produce any admitted contemporaneous signature before the Trial Court. The deposition is riddled with material contradictions regarding the date of execution, and no explanation was offered as to why the scribe was withheld from the witness box..."*  
  > $\to$ **EVIDENCE** (Critical appraisal of witness credibility and documentary proof).
* **Negative Counter-Example**:
  > *"PW-1 stated that the accident occurred at 9:00 PM on MG Road."* (when recited as basic factual narrative without evaluation)  
  > $\to$ Tag as **FACTS**.

---

### 2.5 REASONING
* **Definition**: The substantive judicial rationale, synthesis of statutory provisions, interpretation of constitutional doctrines, reconciliation of binding precedents (*stare decisis*), and formulation of the *ratio decidendi*.
* **Inclusion Criteria**:
  - The Court's analytical voice: *"In our considered view...", "It is settled law that...", "On a harmonious reading of Sections 44 and 45...", "We are unable to subscribe to the view taken by the Full Bench..."*.
  - Detailed precedent review and doctrine formulation.
  - Application of legal principles to the established facts.
* **Exclusion Criteria**:
  - Pure statements of party submissions (tag as `ARGUMENTS`).
  - The final decree, disposition, or sentencing order (tag as `DECISION`).
* **Positive Supreme Court Example**:
  > *"The offence punishable u/s.120B of the IPC will become a scheduled offence only if the conspiracy alleged is of committing an offence which is specifically included in the Schedule. The penal statutes are required to be strictly construed according to the legislative intent. An enlarged interpretation cannot be imparted to rope in offenses that Parliament deliberately chose not to include in the Schedule to PMLA..."*  
  > $\to$ **REASONING** (Doctrinal interpretation of statutory penal provisions).
* **Negative Counter-Example**:
  > *"For the reasons recorded above, the criminal appeal is allowed, and the conviction is set aside."*  
  > $\to$ **NOT REASONING**. This is the operative decree; tag as **DECISION**.

---

### 2.6 DECISION
* **Definition**: The operative conclusion, final ruling, disposal order, directions, sentencing decree, or relief granted/denied by the Supreme Court.
* **Inclusion Criteria**:
  - Final disposition clauses: *"The appeal is accordingly allowed / dismissed...", "The impugned judgment of the High Court is set aside...", "Bail is granted on the following conditions...", "No order as to costs..."*.
  - Specific mandamus orders or court directions to statutory bodies.
* **Exclusion Criteria**:
  - The legal reasons that motivated the decision (tag as `REASONING`).
* **Positive Supreme Court Example**:
  > *"In the result, the appeal succeeds and is allowed. The judgment and order dated 11.12.2006 passed by the High Court of Andhra Pradesh in Appeal Suit No. 2695 of 1989 is hereby set aside, and the decree of the Trial Court is restored. The respondent shall pay costs throughout."*  
  > $\to$ **DECISION** (Operative decree disposing of the appeal).
* **Negative Counter-Example**:
  > *"Held: Art. 39A which deals with equal justice and free legal aid can be construed to be a specie of Art 21 – Citizen must be provided a just adjudicatory forum..."*  
  > $\to$ Note: Even if introduced by "Held:", if the paragraph elaborates constitutional principles without the operative decree, classify as **REASONING**. Only tag as **DECISION** if it conveys the definitive holding or decree.

---

### 2.7 PROCEDURAL
* **Definition**: Formal procedural listings, court metadata, constitution of the bench (coram), appearances of advocates, grant of special leave (*leave granted*), condonation of delay, transfer petitions, and formal court notices.
* **Inclusion Criteria**:
  - Case headers: *CIVIL APPELLATE JURISDICTION: Civil Appeal No. 2435 of 2010*.
  - Bench composition: *[C.T. RAVIKUMAR AND SANJAY KUMAR, JJ.]*.
  - Formal listings of counsel: *Appearances: Basant R., Sr. Adv., Mukesh Kumar, Adv.*.
  - Citations reference tables and case appearance listings.
  - Procedural orders: *Delay condoned. Leave granted. Registry is directed to list for hearing*.
* **Exclusion Criteria**:
  - Procedural history describing the dispute in lower courts (tag as `FACTS`).
* **Positive Supreme Court Example**:
  > *"CASE DETAILS: MOTURU NALINI KANTH v. GAINEDI KALIPRASAD (DEAD, THROUGH LRS.). Civil Appeal No. 2435 of 2010. NOVEMBER 20, 2023. [C.T. RAVIKUMAR AND SANJAY KUMAR, JJ.] OTHER CASE DETAILS INCLUDING IMPUGNED ORDER AND APPEARANCES..."*  
  > $\to$ **PROCEDURAL** (Formal administrative judgment heading and coram details).
* **Negative Counter-Example**:
  > *"The appellant filed a revision petition before the High Court on 15.01.2020 which remained pending for three years."*  
  > $\to$ **NOT PROCEDURAL**. This is part of the case background narrative; tag as **FACTS**.

---

## 3. Disambiguation Guide for Borderline Paragraphs

| Comparison | Boundary Distinction Rule | Resolution Protocol |
| :--- | :--- | :--- |
| **FACTS vs. PROCEDURAL** | `FACTS` relates what the parties did and how the case arose. `PROCEDURAL` relates administrative metadata, counsel appearances, and court listings. | If text lists docket numbers, judges, or appearances $\to$ `PROCEDURAL`. If it describes lower court proceedings $\to$ `FACTS`. |
| **FACTS vs. EVIDENCE** | `FACTS` recites the narrative chronology. `EVIDENCE` evaluates witness credibility, discrepancies in testimony, or forensic reports. | If the court critiques the witness deposition (*contradictions, failure to examine scribe*) $\to$ `EVIDENCE`. If it simply states what happened $\to$ `FACTS`. |
| **ARGUMENTS vs. REASONING** | `ARGUMENTS` is counsel speaking. `REASONING` is the Court speaking. | Look for speech attributions (*"Mr. Sibal argued..."* vs *"In our view..."*). Attribute to `ARGUMENTS` if counsel's submission; attribute to `REASONING` if Court's analysis. |
| **REASONING vs. DECISION** | `REASONING` explains *why* the court rules. `DECISION` tells *what* the court orders. | If the text contains the operative disposition (*"Appeal is allowed; bail granted; set aside"*) $\to$ `DECISION`. If it articulates doctrine $\to$ `REASONING`. |
| **ISSUES vs. ARGUMENTS** | `ISSUES` frames the objective question. `ARGUMENTS` advocates a partisan answer. | If the sentence frames the judicial question (*"The question before us is whether..."*) $\to$ `ISSUES`. |

---

## 4. Double-Annotation & Disagreement Resolution Protocol

To establish a gold-standard evaluation set, 600 paragraphs have been packaged in [`data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet`](file:///Users/angelrao/Desktop/LawLingo/data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet) and `.jsonl`.

### 4.1 Blind Dual Review
* Two legal annotators independently classify each paragraph into one primary label without viewing the other's selection.
* If `annotator_1_primary_label == annotator_2_primary_label`, the label is confirmed as ground truth (`AGREED`).
* If `annotator_1_primary_label != annotator_2_primary_label`:
  1. The record is flagged with `is_disagreement = True` and `disagreement_type = "LABEL_DISCORDANCE"`.
  2. The task escalates to the **Adjudicator** (Senior Legal Specialist).
  3. The Adjudicator reviews both labels, inspects the paragraph context, and issues `adjudicated_primary_label` along with `adjudication_notes`.

### 4.2 Inter-Annotator Agreement (IAA) Target
* **Cohen's Nominal Kappa ($\kappa$)**:
  $$\kappa = \frac{P_o - P_e}{1 - P_e}$$
  Target benchmark across the 7 classes: **$\kappa \ge 0.80$**.
* Class-specific F1-scores will be evaluated to identify boundary confusions (typically `REASONING` vs `DECISION` or `FACTS` vs `EVIDENCE`).

