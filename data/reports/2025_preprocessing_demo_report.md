# LawLingo: 2025 Preprocessing 5-Case Demonstration Report

This report documents the step-by-step 5-stage preprocessing pipeline (**Stage 1: Cleaning**, **Stage 2: Normalization**, **Stage 3: Sentence Segmentation**, **Stage 4: Tokenization**, **Stage 5: Lemmatization**) for 5 representative 2025 Supreme Court judgment cases.

For demonstration and visual comparison purposes, **separate step-by-step text files** have been generated and saved to:
[`data/processed/preprocessed_demo/2025/`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025)

---

## 5-Case Demonstration Summary Table

| Case ID | Original File | Step 1 (Cleaned) | Step 2 (Normalized) | Step 3 (Sentences) | Step 4 (Tokens) | Step 5 (Lemmas) | Final Preprocessed File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `2025_INSC_30` | `2025_INSC_30.txt` | `2025_INSC_30_1_CLEANED.txt` | `2025_INSC_30_2_NORMALIZED.txt` | `2025_INSC_30_3_SENTENCES.txt` | `2025_INSC_30_4_TOKENS.txt` | `2025_INSC_30_5_LEMMAS.txt` | `2025_INSC_30_FINAL_PREPROCESSED.txt` |
| `2025_INSC_31` | `2025_INSC_31.txt` | `2025_INSC_31_1_CLEANED.txt` | `2025_INSC_31_2_NORMALIZED.txt` | `2025_INSC_31_3_SENTENCES.txt` | `2025_INSC_31_4_TOKENS.txt` | `2025_INSC_31_5_LEMMAS.txt` | `2025_INSC_31_FINAL_PREPROCESSED.txt` |
| `2025_INSC_24` | `2025_INSC_24.txt` | `2025_INSC_24_1_CLEANED.txt` | `2025_INSC_24_2_NORMALIZED.txt` | `2025_INSC_24_3_SENTENCES.txt` | `2025_INSC_24_4_TOKENS.txt` | `2025_INSC_24_5_LEMMAS.txt` | `2025_INSC_24_FINAL_PREPROCESSED.txt` |
| `2025_INSC_11` | `2025_INSC_11.txt` | `2025_INSC_11_1_CLEANED.txt` | `2025_INSC_11_2_NORMALIZED.txt` | `2025_INSC_11_3_SENTENCES.txt` | `2025_INSC_11_4_TOKENS.txt` | `2025_INSC_11_5_LEMMAS.txt` | `2025_INSC_11_FINAL_PREPROCESSED.txt` |
| `2025_INSC_33` | `2025_INSC_33.txt` | `2025_INSC_33_1_CLEANED.txt` | `2025_INSC_33_2_NORMALIZED.txt` | `2025_INSC_33_3_SENTENCES.txt` | `2025_INSC_33_4_TOKENS.txt` | `2025_INSC_33_5_LEMMAS.txt` | `2025_INSC_33_FINAL_PREPROCESSED.txt` |

---

## Step-by-Step 5-Stage Output Files Created per Demonstration Case

### Demonstration Case 1: `2025_INSC_30`
- **Case Title**: FRANK VITUS versus NARCOTICS CONTROL BUREAU AND ORS.
- **Original Source File**: [`data/processed/text/2025_INSC_30.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/text/2025_INSC_30.txt)
- **Step-by-Step Demonstration Files Created in `data/processed/preprocessed_demo/2025/`**:
  1. [`2025_INSC_30_1_CLEANED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_30_1_CLEANED.txt) (Stage 1: Cleaning - noise removed)
  2. [`2025_INSC_30_2_NORMALIZED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_30_2_NORMALIZED.txt) (Stage 2: Normalization - spaces & Unicode normalized)
  3. [`2025_INSC_30_3_SENTENCES.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_30_3_SENTENCES.txt) (Stage 3: Sentence Segmentation - 70 sentences detected)
  4. [`2025_INSC_30_4_TOKENS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_30_4_TOKENS.txt) (Stage 4: Tokenization - 2,088 tokens extracted)
  5. [`2025_INSC_30_5_LEMMAS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_30_5_LEMMAS.txt) (Stage 5: Lemmatization - 396 unique lemmas extracted)
  6. [`2025_INSC_30_FINAL_PREPROCESSED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_30_FINAL_PREPROCESSED.txt) (**FINAL Preprocessed Output File**)

- **Character Count Transformation**: 10,913 input chars → 10,610 final chars
- **Page Structure**: 6 Pages (`===== PAGE X =====` markers preserved)

#### BEFORE (Original Extracted Text Snippet):
```text
===== PAGE 1 =====
[2025] 1 S.C.R. 184 : 2025 INSC 30
Frank Vitus
v.
Narcotics Control Bureau and Ors.
(Criminal Appeal No(s). 2814-2815 of 2024)
06 January 2025
[Abhay S. Oka* and Ujjal Bhuyan, JJ.]
Issue for Consideration
```

#### AFTER (Final Preprocessed Text Snippet):
```text
===== PAGE 1 =====
Frank Vitus
v.
Narcotics Control Bureau and Ors.
(Criminal Appeal No(s). 2814-2815 of 2024)
06 January 2025
[Abhay S. Oka* and Ujjal Bhuyan, JJ.]
Issue for Consideration
Whether it is necessary to implead a Foreign Registration Officer
```

---

### Demonstration Case 2: `2025_INSC_31`
- **Case Title**: JIT VINAYAK AROLKAR versus STATE OF GOA & ORS.
- **Original Source File**: [`data/processed/text/2025_INSC_31.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/text/2025_INSC_31.txt)
- **Step-by-Step Demonstration Files Created in `data/processed/preprocessed_demo/2025/`**:
  1. [`2025_INSC_31_1_CLEANED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_31_1_CLEANED.txt) (Stage 1: Cleaning - noise removed)
  2. [`2025_INSC_31_2_NORMALIZED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_31_2_NORMALIZED.txt) (Stage 2: Normalization - spaces & Unicode normalized)
  3. [`2025_INSC_31_3_SENTENCES.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_31_3_SENTENCES.txt) (Stage 3: Sentence Segmentation - 130 sentences detected)
  4. [`2025_INSC_31_4_TOKENS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_31_4_TOKENS.txt) (Stage 4: Tokenization - 3,570 tokens extracted)
  5. [`2025_INSC_31_5_LEMMAS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_31_5_LEMMAS.txt) (Stage 5: Lemmatization - 570 unique lemmas extracted)
  6. [`2025_INSC_31_FINAL_PREPROCESSED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_31_FINAL_PREPROCESSED.txt) (**FINAL Preprocessed Output File**)

- **Character Count Transformation**: 18,378 input chars → 17,917 final chars
- **Page Structure**: 9 Pages (`===== PAGE X =====` markers preserved)

#### BEFORE (Original Extracted Text Snippet):
```text
===== PAGE 1 =====
[2025] 1 S.C.R. 230 : 2025 INSC 31
Jit Vinayak Arolkar
v.
State of Goa & Ors.
(Criminal Appeal No. 393 of 2024)
06 January 2025
[Abhay S. Oka* and Ujjal Bhuyan, JJ.]
Issue for Consideration
```

#### AFTER (Final Preprocessed Text Snippet):
```text
===== PAGE 1 =====
Jit Vinayak Arolkar
v.
State of Goa & Ors.
(Criminal Appeal No. 393 of 2024)
06 January 2025
[Abhay S. Oka* and Ujjal Bhuyan, JJ.]
Issue for Consideration
By the impugned judgment, the High Court has dismissed a writ
```

---

### Demonstration Case 3: `2025_INSC_24`
- **Case Title**: KRISHNA DEVI @ SABITRI DEVI (RANI) M/S S.R. ENGINEERING CONSTRUCTION versus UNION OF INDIA & ORS.
- **Original Source File**: [`data/processed/text/2025_INSC_24.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/text/2025_INSC_24.txt)
- **Step-by-Step Demonstration Files Created in `data/processed/preprocessed_demo/2025/`**:
  1. [`2025_INSC_24_1_CLEANED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_24_1_CLEANED.txt) (Stage 1: Cleaning - noise removed)
  2. [`2025_INSC_24_2_NORMALIZED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_24_2_NORMALIZED.txt) (Stage 2: Normalization - spaces & Unicode normalized)
  3. [`2025_INSC_24_3_SENTENCES.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_24_3_SENTENCES.txt) (Stage 3: Sentence Segmentation - 174 sentences detected)
  4. [`2025_INSC_24_4_TOKENS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_24_4_TOKENS.txt) (Stage 4: Tokenization - 5,311 tokens extracted)
  5. [`2025_INSC_24_5_LEMMAS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_24_5_LEMMAS.txt) (Stage 5: Lemmatization - 694 unique lemmas extracted)
  6. [`2025_INSC_24_FINAL_PREPROCESSED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_24_FINAL_PREPROCESSED.txt) (**FINAL Preprocessed Output File**)

- **Character Count Transformation**: 26,897 input chars → 26,287 final chars
- **Page Structure**: 12 Pages (`===== PAGE X =====` markers preserved)

#### BEFORE (Original Extracted Text Snippet):
```text
===== PAGE 1 =====
[2025] 1 S.C.R. 81 : 2025 INSC 24
Krishna Devi @ Sabitri Devi (Rani) M/s S.R. Engineering
Construction
v.
Union of India & Ors.
(Civil Appeal No. 47 of 2025)
03 January 2025
[Pamidighantam Sri Narasimha* and Sandeep Mehta, JJ.]
```

#### AFTER (Final Preprocessed Text Snippet):
```text
===== PAGE 1 =====
Krishna Devi @ Sabitri Devi (Rani) M/s S.R. Engineering
Construction
v.
Union of India & Ors.
(Civil Appeal No. 47 of 2025)
03 January 2025
[Pamidighantam Sri Narasimha* and Sandeep Mehta, JJ.]
Issue for Consideration
```

---

### Demonstration Case 4: `2025_INSC_11`
- **Case Title**: THE STATE, CENTRAL BUREAU OF INVESTIGATION versus A. SATISH KUMAR & ORS.
- **Original Source File**: [`data/processed/text/2025_INSC_11.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/text/2025_INSC_11.txt)
- **Step-by-Step Demonstration Files Created in `data/processed/preprocessed_demo/2025/`**:
  1. [`2025_INSC_11_1_CLEANED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_11_1_CLEANED.txt) (Stage 1: Cleaning - noise removed)
  2. [`2025_INSC_11_2_NORMALIZED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_11_2_NORMALIZED.txt) (Stage 2: Normalization - spaces & Unicode normalized)
  3. [`2025_INSC_11_3_SENTENCES.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_11_3_SENTENCES.txt) (Stage 3: Sentence Segmentation - 246 sentences detected)
  4. [`2025_INSC_11_4_TOKENS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_11_4_TOKENS.txt) (Stage 4: Tokenization - 9,279 tokens extracted)
  5. [`2025_INSC_11_5_LEMMAS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_11_5_LEMMAS.txt) (Stage 5: Lemmatization - 1,009 unique lemmas extracted)
  6. [`2025_INSC_11_FINAL_PREPROCESSED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_11_FINAL_PREPROCESSED.txt) (**FINAL Preprocessed Output File**)

- **Character Count Transformation**: 49,835 input chars → 48,689 final chars
- **Page Structure**: 21 Pages (`===== PAGE X =====` markers preserved)

#### BEFORE (Original Extracted Text Snippet):
```text
===== PAGE 1 =====
[2025] 1 S.C.R. 130 : 2025 INSC 11
The State, Central Bureau of Investigation
v.
A. Satish Kumar & Ors.
(Criminal Appeal No. 898 of 2024)
02 January 2025
[C.T. Ravikumar* and Rajesh Bindal, JJ.]
Issue for Consideration
```

#### AFTER (Final Preprocessed Text Snippet):
```text
===== PAGE 1 =====
The State, Central Bureau of Investigation
v.
A. Satish Kumar & Ors.
(Criminal Appeal No. 898 of 2024)
02 January 2025
[C.T. Ravikumar* and Rajesh Bindal, JJ.]
Issue for Consideration
Merely because a Central Government employee works within the
```

---

### Demonstration Case 5: `2025_INSC_33`
- **Case Title**: GEETHA V.M. & ORS. versus RETHNASENAN K. & ORS.
- **Original Source File**: [`data/processed/text/2025_INSC_33.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/text/2025_INSC_33.txt)
- **Step-by-Step Demonstration Files Created in `data/processed/preprocessed_demo/2025/`**:
  1. [`2025_INSC_33_1_CLEANED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_33_1_CLEANED.txt) (Stage 1: Cleaning - noise removed)
  2. [`2025_INSC_33_2_NORMALIZED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_33_2_NORMALIZED.txt) (Stage 2: Normalization - spaces & Unicode normalized)
  3. [`2025_INSC_33_3_SENTENCES.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_33_3_SENTENCES.txt) (Stage 3: Sentence Segmentation - 404 sentences detected)
  4. [`2025_INSC_33_4_TOKENS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_33_4_TOKENS.txt) (Stage 4: Tokenization - 11,624 tokens extracted)
  5. [`2025_INSC_33_5_LEMMAS.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_33_5_LEMMAS.txt) (Stage 5: Lemmatization - 1,187 unique lemmas extracted)
  6. [`2025_INSC_33_FINAL_PREPROCESSED.txt`](file:///Users/angelrao/Desktop/LawLingo/data/processed/preprocessed_demo/2025/2025_INSC_33_FINAL_PREPROCESSED.txt) (**FINAL Preprocessed Output File**)

- **Character Count Transformation**: 61,375 input chars → 59,830 final chars
- **Page Structure**: 27 Pages (`===== PAGE X =====` markers preserved)

#### BEFORE (Original Extracted Text Snippet):
```text
===== PAGE 1 =====
[2025] 1 S.C.R. 515 : 2025 INSC 33
Geetha V.M. & Ors.
v.
Rethnasenan K. & Ors.
(Civil Appeal No(s). 3994-3997 of 2024)
03 January 2025
[J.K. Maheshwari* and Rajesh Bindal, JJ.]
Issue for Consideration
```

#### AFTER (Final Preprocessed Text Snippet):
```text
===== PAGE 1 =====
Geetha V.M. & Ors.
v.
Rethnasenan K. & Ors.
(Civil Appeal No(s). 3994-3997 of 2024)
03 January 2025
[J.K. Maheshwari* and Rajesh Bindal, JJ.]
Issue for Consideration
Whether the option exercised by Directorate of Health Services
```

---
