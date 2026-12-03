# LawLingo: Dataset Exploration Report (Phase 1)

## A. Dataset Source
- **Dataset Name**: Official Indian Supreme Court Judgments Dataset
- **Registry / Source URL**: [AWS Open Data Registry - Indian Supreme Court Judgments](https://registry.opendata.aws/indian-supreme-court-judgments/)
- **GitHub Repository**: [vanga/indian-supreme-court-judgments](https://github.com/vanga/indian-supreme-court-judgments)
- **S3 Bucket Path**: `s3://indian-supreme-court-judgments/metadata/parquet/`
- **Access Protocol**: Public AWS S3 direct access using `--no-sign-request`.

## B. License
- **License Type**: Open Data / Public Domain Legal Records.
- **Usage Scope**: Indian Supreme Court judicial decisions and public court records made available for educational, research, and natural language processing applications.

## C. Years Selected
- **Selected Years**: **2023, 2024, and 2025**.
- **Corpus Role**: Serves as the initial **PREVIOUS CASE CORPUS** for similarity matching and passage retrieval in LawLingo.

## D. Total Number of Judgments
- **Total Judgments**: **2,535** Supreme Court judgments across the 3-year corpus.

## E. Year-Wise Judgment Counts
| Year | Judgment Count | Percentage of Corpus | Date Range |
| :--- | :--- | :--- | :--- |
| **2023** | 856 | 33.77% | 01-02-2023 to 31-10-2023 |
| **2024** | 782 | 30.85% | 01-02-2024 to 31-07-2024 |
| **2025** | 897 | 35.38% | 01-01-2025 to 31-07-2025 |
| **Total** | **2,535** | **100.00%** | **01-02-2023 to 31-07-2025** |

## F. Metadata Fields Available
The metadata parquet files contain **18 structural fields**:
1. `title`: Full title of the case (e.g., Petitioner vs. Respondent & Ors.).
2. `petitioner`: Petitioner / Appellant name.
3. `respondent`: Respondent name.
4. `description`: Abstract / summary description of the case (where available).
5. `judge`: Coram / bench of presiding judges.
6. `author_judge`: Specific author judge (100% blank in metadata parquet; present in opinion text).
7. `citation`: Official neutral citation assigned by the Supreme Court of India.
8. `case_id`: Official case identification string.
9. `cnr`: Case Record / Case Number Record identifier.
10. `decision_date`: Date judgment was pronounced (DD-MM-YYYY format).
11. `disposal_nature`: Legal disposition category (e.g., Appeal(s) allowed, Dismissed, Disposed off).
12. `court`: Presiding court name ("Supreme Court of India").
13. `available_languages`: Translation language codes (e.g., ENG, HIN, PUN, TEL, GUJ).
14. `raw_html`: Raw HTML content string / metadata artifact.
15. `path`: Relative S3 PDF object key path.
16. `nc_display`: Neutral Citation display label.
17. `scraped_at`: Timestamp of metadata scraping.
18. `year`: Calendar year partition integer.

## G. Missing-Value Analysis
Analysis across all **2,535** records:

| Metadata Field | Missing / Blank Count | Missing Percentage | Impact on Retrieval Phase |
| :--- | :--- | :--- | :--- |
| `title` | 0 | 0.0% | None (Complete) |
| `citation` | 0 | 0.0% | None (Complete) |
| `decision_date` | 0 | 0.0% | None (Complete) |
| `court` | 0 | 0.0% | None (Complete) |
| `path` | 0 | 0.0% | None (Complete) |
| `judge` | 10 | 0.39% | Low (0.39% missing) |
| `petitioner` | 17 | 0.67% | Low (0.67% missing) |
| `respondent` | 17 | 0.67% | Low (0.67% missing) |
| `case_id` | 37 | 1.46% | Low (1.46% missing; CNR/Citation available) |
| `disposal_nature` | 142 | 5.6% | Moderate (5.60% blank) |
| `available_languages` | 920 | 36.29% | None (Defaults to English original) |
| `description` | 1617 | 63.79% | High (Requires full PDF text extraction in Phase 2) |
| `author_judge` | 2535 | 100.0% | High (Requires extracting bench header from PDF text) |

## H. Duplicate Analysis
- **Duplicate `case_id` instances**: **46** duplicate occurrences across the corpus.
- **Duplicate `title` instances**: **14** duplicate occurrences across the corpus.
- **Root Cause**: Certain connected matters, consolidated appeals, or multi-part orders were issued under identical titles or case IDs on separate dates.

## I. Language Analysis
- **Primary Language**: 100% of Supreme Court judgments in this dataset are authored in **English**.
- **Translation Metadata**: The `available_languages` field documents available translations created under Supreme Court translation initiatives (e.g., Hindi `HIN`, Punjabi `PUN`, Telugu `TEL`, Gujarati `GUJ`, Malayalam `MAL`, Marathi `MAR`, Tamil `TAM`).
- **Corpus Qualification**: All **2,535** records qualify for the English legal case corpus.

## J. Court Analysis
- **Unique Courts**: 1 court (`Supreme Court of India`).
- **Jurisdiction**: Highest judicial authority in India.

## K. Decision-Date Analysis
- **2023 Date Span**: `01-02-2023` to `31-10-2023`
- **2024 Date Span**: `01-02-2024` to `31-07-2024`
- **2025 Date Span**: `01-01-2025` to `31-07-2025`
- **Temporal Distribution**: High consistency across operational judicial months.

## L. Disposal-Nature Analysis
Top legal disposal categories across the 2023–2025 corpus:

| Disposal Nature | Count | Percentage |
| :--- | :--- | :--- |
| **Appeal(s) allowed** | 1,152 | 45.44% |
| **Dismissed** | 561 | 22.13% |
| **Disposed off** | 399 | 15.74% |
| **Case Partly allowed** | 123 | 4.85% |
| **Unspecified / Blank** | 142 | 5.60% |
| **Directions issued** | 36 | 1.42% |

## M. Example Records
Below is a sample of representative case records from `data/reports/sample_cases.csv`:

| Case ID | Title | Citation | Decision Date | Disposal Nature | Year |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `2023 INSC 1043` | ELDECO HOUSING AND INDUSTRIES LIMITED  v... | `[2023] 16 S.C.R. 872` | 30-11-2023 | Appeal(s) allowed | 2023 |
| `2023 INSC 1047` | RAM LAL versus STATE OF RAJASTHAN & ORS. | `[2023] 15 S.C.R. 808` | 04-12-2023 | Appeal(s) allowed | 2023 |
| `2023 INSC 770` | CENTRAL BUREAU OF INVESTIGATION versus N... | `[2023] 14 S.C.R. 306` | 25-08-2023 | Appeal(s) allowed | 2023 |
| `2023 INSC 719` | SECURITIES AND EXCHANGE BOARD OF INDIA v... | `[2023] 6 S.C.R. 419` | 08-02-2023 | Appeal(s) allowed | 2023 |
| `2023 INSC 102` | ROPPEN TRANSPORTATION SERVICES PVT LTD v... | `[2023] 5 S.C.R. 571` | 07-02-2023 | Disposed off | 2023 |

*(Full 20 representative records exported to `data/reports/sample_cases.csv`)*.

## N. Limitations
1. **Metadata Only**: The metadata parquet files provide legal headers and citations but omit the full opinion text.
2. **Missing `author_judge`**: The specific authoring judge is blank in metadata parquet and must be extracted from judgment headers.
3. **Missing `description` (63.8%)**: Case facts and issues must be extracted directly from full PDF judgment texts in subsequent phases.

## O. Recommendation for the Next Phase
- **Next Phase**: **PDF Collection and PDF-to-Text Extraction (Phase 2)**.
- **Expected Download Size**: **780.86 MB** for English PDF archives (`2023`: 400.91 MB, `2024`: 203.09 MB, `2025`: 176.87 MB).
- **Extraction Goal**: Convert raw judgment PDFs into clean text files, extract legal facts, issues, statutes cited, and bench opinions for indexing in LawLingo's IR engine.
