# LawLingo: 2023–2025 Full Corpus Preprocessing Summary Report

This report summarizes the execution of the 5-stage preprocessing pipeline (**Stage 1: Cleaning**, **Stage 2: Normalization**, **Stage 3: Sentence Segmentation**, **Stage 4: Tokenization**, **Stage 5: Lemmatization**) across the complete Indian Supreme Court judgment dataset (2023–2025).

---

## Preprocessing Overview by Year

| Year | Metadata Records | TXT Files Processed | Failed Files | Warnings | Output Directory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2023** | 856 | 849 | 0 | 0 | [`data/processed/preprocessed/2023/`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed/2023) |
| **2024** | 782 | 745 | 0 | 0 | [`data/processed/preprocessed/2024/`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed/2024) |
| **2025** | 897 | 894 | 0 | 894 | [`data/processed/preprocessed/2025/`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed/2025) |
| **TOTAL** | **2535** | **2488** | **0** | **894** | [`data/processed/preprocessed/`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed) |

---

## Total Statistics Across Complete 2023–2025 Preprocessed Corpus

- **Total Preprocessed Judgments**: 2,488 files
- **Total Input Characters**: 126,467,382
- **Total Final Preprocessed Characters**: 123,340,151
- **Total Sentences Segmented**: 809,703
- **Total Tokens Extracted**: 24,168,316
- **Validation Report CSV**: [`data/reports/corpus_2023_2025_preprocessing_validation.csv`](file:///Users/angelrao/Desktop/LawLingo/data/reports/corpus_2023_2025_preprocessing_validation.csv)

---

## 5-Stage Preprocessing Pipeline Summary

1. **Stage 1: Legal Text Cleaning**
   - Stripped PDF margin single-letter noise (`A`-`H`).
   - Removed repeated running headers (`SUPREME COURT REPORTS`, `[YYYY] N S.C.R.`, `CASE DETAILS`).
   - Filtered standalone page numbers.
   - Repaired split line-break hyphenations (e.g. `ap- pellant` -> `appellant`) while preserving compound terms (e.g. `inter-se`, `bonafide`).
2. **Stage 2: Text Normalization**
   - Unicode NFKC standardization.
   - Whitespace and paragraph break cleanups.
   - Preserved `===== PAGE X =====` page markers.
3. **Stage 3: Sentence Segmentation**
   - Segmented text using spaCy sentence boundary detection.
4. **Stage 4: Tokenization**
   - Tokenized words while retaining legal citations, act numbers, and section names.
5. **Stage 5: Lemmatization**
   - Base form lemma extraction per sentence.
