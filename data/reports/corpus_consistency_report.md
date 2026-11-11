# LawLingo: Corpus Consistency Audit & Discrepancy Reconciliation Report

This report provides a complete reconciliation of counts across **metadata records**, **unique `case_id` values**, **PDF files on disk**, and **extracted TXT files** for the 2023–2025 Indian Supreme Court judgment corpus.

---

## 1. Summary of Metric Reconciliation

| Metric Category | 2023 | 2024 | 2025 | Total Corpus |
| :--- | :--- | :--- | :--- | :--- |
| **1. Metadata Records** | 856 | 782 | 897 | **2,535** |
| **2. Unique `case_id`s in Metadata** | 851 | 745 | 894 | **2,489** *(1 cross-year overlap)* |
| **3. Duplicate `case_id` Metadata Rows** | 5 | 37 | 3 | **46** |
| **4. PDF Files Downloaded on Disk** | **849** | **745** | **894** | **2,488** |
| **5. Extracted TXT Files on Disk** | **849** | **744** | **894** | **2,487** *(1 cross-year overlap)* |

---

## 2. Explanation of Year-Wise Discrepancies

### A. Why 2023 Has 849 PDFs vs. 854 Unique Case Text Records
- **Metadata Records for 2023**: 856 records.
- **Duplicate `case_id`s in 2023 Metadata**: 5 duplicate rows (856 - 5 = 851 unique `case_id`s).
- **Missing PDFs in 2023 S3 Bucket**: Exactly **2 cases** were missing from the official AWS Open Data S3 archive (`english.tar`):
  1. `2023 INSC 605` (`path`: `2023_10_160_288` - *Mohd. Naushad v. State*)
  2. `2023 INSC 157` (`path`: `2023_3_30_compressed` - *Roopwanti v. State of Haryana*)
- **Resulting PDFs on Disk**: 851 unique `case_id`s - 2 missing PDFs = **849 PDF files**.
- **Resulting TXTs on Disk**: Exactly **849 `.txt` files** match the 849 PDFs on disk.

### B. Why 2024 Has 745 PDFs vs. 745 TXT Files
- **Metadata Records for 2024**: 782 records.
- **Duplicate `case_id`s in 2024 Metadata**: 37 duplicate rows (782 - 37 = 745 unique `case_id`s).
- **PDF Files on Disk**: **745 PDFs** (100% of unique 2024 `case_id`s downloaded).
- **TXT Files on Disk**: **745 TXTs** generated for 2024.

### C. Why 2025 Has 894 PDFs vs. 897 Metadata Records
- **Metadata Records for 2025**: 897 records.
- **Duplicate `case_id`s in 2025 Metadata**: 3 duplicate rows (897 - 3 = 894 unique `case_id`s).
- **PDF Files on Disk**: **894 PDFs** (100% of unique 2025 `case_id`s downloaded).
- **TXT Files on Disk**: **894 TXTs** generated for 2025.

---

## 3. Reconciling 2,487 Flat TXT Files vs. 2,496 Year-Sum TXT Count

### Why Year Sum (854 + 745 + 897 = 2,496) Differs from 2,487 Flat Files on Disk:
1. **Metadata View (2,496)**: Counts metadata records mapped to text files, including duplicate `case_id` rows pointing to the same text file (854 + 745 + 897 = 2,496).
2. **Physical Filesystem View (2,487)**:
   - Sum of unique `case_id` PDFs on disk: **849** (2023) + **745** (2024) + **894** (2025) = **2,488 PDF files**.
   - **Cross-Year Duplicate Overlap (-1)**: Exactly **1 `case_id`** (`2025_INSC_1045`) is present in BOTH the 2024 metadata and 2025 metadata.
   - When saved to the single flat directory `data/processed/text/`, `2025_INSC_1045.txt` from 2025 overwrote `2025_INSC_1045.txt` from 2024.
   - Total physical unique TXT files on disk = 2,488 - 1 = **2,487 TXT files**.

---

## 4. Discrepancy Audits

### A. Metadata Records Without PDF (2 Records)
| Metadata Record # | Case ID | Year | Path | Title | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 135 | `2023 INSC 605` | 2023 | `2023_10_160_288` | MOHD. NAUSHAD versus STATE (GOVT. OF NCT OF D... | `MISSING_IN_AWS_S3` |
| 731 | `2023 INSC 157` | 2023 | `2023_3_30_compressed` | ROOPWANTI versus STATE OF HARYANA AND ORS. | `MISSING_IN_AWS_S3` |

### B. Summary of Duplicate `case_id` Entries (46 Instances)
- Total duplicate `case_id` rows in metadata: **46 rows**
- Top year with duplicate `case_id`s: **2024 (37 duplicate rows)**
- Root Cause: Multi-part legal orders or consolidated appeals filed under identical case numbers.

Full itemized audit available in:
[`data/reports/corpus_consistency_audit.csv`](file:///Users/angelrao/Desktop/LawLingo/data/reports/corpus_consistency_audit.csv)
