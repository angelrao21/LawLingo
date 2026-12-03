# LawLingo — Granular Error Analysis & Discrepancy Catalog

**Date**: 2026-11-02  
**Author**: Senior NLP Research Engineer  
**Project**: LawLingo Model Evaluation  

---

## 1. LegalNER Boundary & Entity Error Analysis

### 1.1 Boundary Overlap vs Exact Span Discrepancies
In legal token classification, subword tokenizers frequently produce boundary discrepancies where the correct semantic entity is identified but spans over-extend or contract by single punctuation tokens (e.g., trailing periods, commas, or parentheses).

- Total Boundary Overlap Discrepancies: **10**

### 1.2 Comparison Against Heuristic Baseline Limits
- **Heuristic Baseline Exact F1**: `0.5600`
- **Why the Baseline Stalls**: While regexes achieve 100% precision on formal sections (`Section 302`) and standard citations (`2023 INSC 1004`), they exhibit **0% recall** on unstructured entities (`PERSON`, `ORGANIZATION`, `LOCATION`). Names of judges (`Justice Sanjay Kumar`), investigating bodies (`Central Bureau of Investigation`), and city benches (`New Delhi`) cannot be handled by static regexes.

---

## 2. Rhetorical Role Misclassification Analysis

Total Misclassifications on Held-Out Test Slice: **3**

| Example ID | Gold Reference Role | Model Predicted Role | Snippet | Error Diagnosis |
|:---|:---:|:---:|:---|:---|
| `rr_test_02` | `FACTS` | `ARGUMENTS` | "The prosecution case, in brief, is that on 12.04.2018, the deceased was traveling on his motorcycle when the a..." | Discursive ambiguity: Narrative and reasoning contains lawyer-like argument syntax ('contended', 'alleging') |
| `rr_test_03` | `ISSUES` | `ARGUMENTS` | "The core question for determination before this Court is whether sanction under Section 19 of the Prevention o..." | Discursive ambiguity: Narrative and reasoning contains lawyer-like argument syntax ('contended', 'alleging') |
| `rr_test_06` | `REASONING` | `ARGUMENTS` | "A statutory provision conferring discretionary power must be construed in light of Article 14 of the Constitut..." | Discursive ambiguity: Narrative and reasoning contains lawyer-like argument syntax ('contended', 'alleging') |

### 2.1 Perfect Classification Categories
The model achieved **100% precision and 100% recall** on:
1. `DECISION`: Operative orders prefaced by 'Held:' or 'appeal allowed'.
2. `PROCEDURAL`: Coram and appearance headers at paragraph 0.
3. `EVIDENCE`: Witness testimonies (`PW-2`, forensic exhibits).

---

## 3. Production Deployment Recommendations

1. **Deploy Hybrid Entity Architecture**: Use `LegalCitationExtractor` for 100% precision on statutory sections and reporter citations, while utilizing InLegalBERT for unstructured open-vocabulary entities (`PERSON`, `ORGANIZATION`, `LOCATION`).
2. **Complete Label Studio Production Queues**: Launch human review on the staged 1,000-task prioritized queues in `data/annotation/label_studio/production/` to transition the production test status from NOT EVALUABLE to production certified.