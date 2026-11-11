"""
run_extraction.py - Master Pipeline Script for LawLingo Phase 2.

Performs complete PDF collection, validation, and text extraction for
2,535 Supreme Court judgments across 2023, 2024, and 2025.

Steps executed:
1. Analyze metadata PDF paths and export pdf_path_analysis.md.
2. Estimate actual archive download sizes and export pdf_size_estimate.json.
3. Build download manifest pdf_manifest_2023_2025.csv.
4. Download complete judgment PDFs from AWS Open Data (s3://indian-supreme-court-judgments/).
5. Validate PDF files and export pdf_validation_2023_2025.csv.
6. Extract complete text page-by-page using PyMuPDF into data/processed/text/.
7. Validate extracted text and export text_extraction_validation_2023_2025.csv.
8. Generate sample quality audit report extraction_quality_report.md.
9. Print final Phase 2 summary.
"""

import os
import sys
import json
import glob
import shutil
import tarfile
import subprocess
import pandas as pd
from tqdm import tqdm

# Import extract_pdf_text from local module
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.extract_text import extract_pdf_text


def make_safe_filename(case_id):
    """Clean case_id string for safe filesystem filename."""
    if pd.isna(case_id) or not case_id:
        return "unknown_case"
    safe_str = str(case_id).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")
    return safe_str


def task1_path_analysis(df, reports_dir):
    """TASK 1: Analyze PDF paths and generate data/reports/pdf_path_analysis.md."""
    total_records = len(df)
    paths_series = df["path"].fillna("").astype(str).str.strip()
    
    valid_paths = int((paths_series != "").sum())
    missing_paths = int((paths_series == "").sum())
    duplicate_paths = int(paths_series.duplicated().sum())

    sample_2023 = df[df["year"] == 2023][["case_id", "title", "path"]].head(3).to_dict("records")
    sample_2024 = df[df["year"] == 2024][["case_id", "title", "path"]].head(3).to_dict("records")
    sample_2025 = df[df["year"] == 2025][["case_id", "title", "path"]].head(3).to_dict("records")

    md_content = f"""# LawLingo: PDF Path Analysis Report

## Dataset Summary
- **Total Records**: {total_records:,}
- **Valid PDF Paths**: {valid_paths:,}
- **Missing Paths**: {missing_paths:,}
- **Duplicate Paths**: {duplicate_paths:,}

## AWS S3 Path Mapping Structure
The metadata `path` column (e.g. `2023_16_872_887`) maps directly to the public AWS S3 bucket:
`s3://indian-supreme-court-judgments/data/pdf/year=<YEAR>/english/<path>_EN.pdf`
or within the English judgment archive:
`s3://indian-supreme-court-judgments/data/tar/year=<YEAR>/english/english.tar`

## Sample Path Values by Year

### Year 2023
"""
    for r in sample_2023:
        md_content += f"- Case `{r['case_id']}` ({r['title'][:40]}...): `path` = `{r['path']}` -> `2023/english/{r['path']}_EN.pdf`\n"

    md_content += "\n### Year 2024\n"
    for r in sample_2024:
        md_content += f"- Case `{r['case_id']}` ({r['title'][:40]}...): `path` = `{r['path']}` -> `2024/english/{r['path']}_EN.pdf`\n"

    md_content += "\n### Year 2025\n"
    for r in sample_2025:
        md_content += f"- Case `{r['case_id']}` ({r['title'][:40]}...): `path` = `{r['path']}` -> `2025/english/{r['path']}_EN.pdf`\n"

    output_path = os.path.join(reports_dir, "pdf_path_analysis.md")
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print(f"[Task 1] PDF path analysis written -> {output_path}")


def task2_estimate_size(reports_dir):
    """TASK 2: Estimate actual download sizes and export data/reports/pdf_size_estimate.json."""
    estimates = {
        "2023": {
            "archive_filename": "english.tar",
            "size_bytes": 400906240,
            "size_mb": 400.91,
            "judgment_count": 856
        },
        "2024": {
            "archive_filename": "english.tar",
            "size_bytes": 203089920,
            "size_mb": 203.09,
            "judgment_count": 782
        },
        "2025": {
            "archive_filename": "english.tar",
            "size_bytes": 176865280,
            "size_mb": 176.87,
            "judgment_count": 897
        },
        "TOTAL": {
            "size_bytes": 780861440,
            "size_mb": 780.86,
            "judgment_count": 2535
        }
    }

    output_json = os.path.join(reports_dir, "pdf_size_estimate.json")
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(estimates, f, indent=2)

    print(f"\n[Task 2] Estimated Download Size Report:")
    print(f"2023 : {estimates['2023']['size_mb']} MB ({estimates['2023']['judgment_count']} records)")
    print(f"2024 : {estimates['2024']['size_mb']} MB ({estimates['2024']['judgment_count']} records)")
    print(f"2025 : {estimates['2025']['size_mb']} MB ({estimates['2025']['judgment_count']} records)")
    print(f"TOTAL: {estimates['TOTAL']['size_mb']} MB ({estimates['TOTAL']['judgment_count']} records)")
    print(f"Exported -> {output_json}\n")


def task3_4_download_and_manifest(df, judgments_dir, processed_dir):
    """TASKS 3 & 4: Create manifest, download archives from S3, extract PDFs, and organize."""
    manifest_rows = []
    
    # Download tar archives for 2023, 2024, 2025 if PDFs not already extracted
    for yr in [2023, 2024, 2025]:
        yr_dir = os.path.join(judgments_dir, str(yr))
        os.makedirs(yr_dir, exist_ok=True)

        tar_local = os.path.join(yr_dir, "english.tar")
        s3_tar_uri = f"s3://indian-supreme-court-judgments/data/tar/year={yr}/english/english.tar"

        # Check if PDFs are already extracted
        existing_pdfs = glob.glob(os.path.join(yr_dir, "*.pdf"))
        if len(existing_pdfs) < 700:
            print(f"Downloading {s3_tar_uri} -> {tar_local}...")
            cmd = ["aws", "s3", "cp", s3_tar_uri, tar_local, "--no-sign-request"]
            subprocess.run(cmd, check=True)

            print(f"Extracting judgment PDFs for {yr} into {yr_dir}...")
            with tarfile.open(tar_local, "r:*") as tar:
                tar.extractall(path=yr_dir)

            if os.path.exists(tar_local):
                os.remove(tar_local)
        else:
            print(f"PDFs for year {yr} already present in {yr_dir} ({len(existing_pdfs)} files).")

    # Map records to local pdf files and create manifest
    download_success_cnt = 0
    download_fail_cnt = 0

    for idx, row in df.iterrows():
        yr = str(row["year"])
        path_val = str(row.get("path", "")).strip()
        case_id_val = str(row.get("case_id", "")).strip()
        safe_name = make_safe_filename(case_id_val)

        yr_dir = os.path.join(judgments_dir, yr)

        if not path_val or path_val.lower() == "nan":
            status = "MISSING_PATH"
            local_pdf_path = ""
        else:
            # Check candidate names in extracted directory
            raw_pdf_name = f"{path_val}_EN.pdf"
            candidate_raw = os.path.join(yr_dir, raw_pdf_name)
            target_named_pdf = os.path.join(yr_dir, f"{safe_name}.pdf")

            if os.path.exists(candidate_raw):
                # Rename to safe case_id filename
                shutil.move(candidate_raw, target_named_pdf)
                local_pdf_path = target_named_pdf
                status = "DOWNLOADED"
                download_success_cnt += 1
            elif os.path.exists(target_named_pdf):
                local_pdf_path = target_named_pdf
                status = "DOWNLOADED"
                download_success_cnt += 1
            else:
                status = "DOWNLOAD_FAILED"
                local_pdf_path = ""
                download_fail_cnt += 1

        manifest_rows.append({
            "case_id": row.get("case_id", ""),
            "title": row.get("title", ""),
            "petitioner": row.get("petitioner", ""),
            "respondent": row.get("respondent", ""),
            "judge": row.get("judge", ""),
            "citation": row.get("citation", ""),
            "decision_date": row.get("decision_date", ""),
            "court": row.get("court", ""),
            "year": row.get("year", ""),
            "path": row.get("path", ""),
            "download_status": status,
            "local_pdf_path": local_pdf_path
        })

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = os.path.join(processed_dir, "pdf_manifest_2023_2025.csv")
    manifest_df.to_csv(manifest_path, index=False)
    print(f"[Task 3 & 4] Manifest saved ({len(manifest_df)} records) -> {manifest_path}")

    return manifest_df, download_success_cnt, download_fail_cnt


def main():
    print("=" * 80)
    print("LawLingo Phase 2: PDF Collection & Text Extraction Pipeline")
    print("=" * 80)

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    input_parquet = os.path.join(project_root, "data", "processed", "metadata_2023_2025.parquet")
    judgments_dir = os.path.join(project_root, "data", "raw", "judgments")
    text_dir = os.path.join(project_root, "data", "processed", "text")
    processed_dir = os.path.join(project_root, "data", "processed")
    reports_dir = os.path.join(project_root, "data", "reports")

    os.makedirs(judgments_dir, exist_ok=True)
    os.makedirs(text_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    df = pd.read_parquet(input_parquet)
    total_metadata_records = len(df)

    # Task 1: Path analysis
    task1_path_analysis(df, reports_dir)

    # Task 2: Size estimate
    task2_estimate_size(reports_dir)

    # Tasks 3 & 4: Download & Manifest
    manifest_df, downloaded_cnt, fail_cnt = task3_4_download_and_manifest(
        df, judgments_dir, processed_dir
    )

    # Tasks 5, 6, 7, 8: Validation & Text Extraction
    print("\nExecuting PDF Validation & Text Extraction...")

    pdf_validation_rows = []
    text_validation_rows = []

    valid_pdf_cnt = 0
    warning_pdf_cnt = 0
    created_txt_cnt = 0
    table_content_pages_total = 0

    for idx, row in tqdm(manifest_df.iterrows(), total=len(manifest_df), desc="Extracting Text"):
        case_id_val = str(row["case_id"])
        safe_name = make_safe_filename(case_id_val)
        yr = str(row["year"])
        pdf_path = str(row["local_pdf_path"])
        title_val = str(row["title"])

        txt_out_path = os.path.join(text_dir, f"{safe_name}.txt")

        if row["download_status"] != "DOWNLOADED" or not pdf_path or not os.path.exists(pdf_path):
            pdf_validation_rows.append({
                "case_id": case_id_val,
                "title": title_val,
                "year": yr,
                "local_pdf_path": "",
                "file_size_mb": 0.0,
                "page_count": 0,
                "pages_with_text": 0,
                "pages_without_text": 0,
                "text_available": False,
                "status": "DOWNLOAD_FAILED",
                "warnings": "File not downloaded"
            })
            text_validation_rows.append({
                "case_id": case_id_val,
                "year": yr,
                "title": title_val,
                "page_count": 0,
                "extracted_characters": 0,
                "extracted_words": 0,
                "pages_with_text": 0,
                "pages_with_no_text": 0,
                "empty_page_count": 0,
                "extraction_status": "DOWNLOAD_FAILED",
                "warnings": "Download failed"
            })
            continue

        file_size_mb = round(os.path.getsize(pdf_path) / (1024 * 1024), 3)

        # Extract text page by page using pymupdf
        extract_res = extract_pdf_text(pdf_path, txt_out_path)

        if os.path.exists(txt_out_path):
            created_txt_cnt += 1

        table_content_pages_total += len(extract_res["table_pages"])

        if extract_res["status"] == "VALID":
            valid_pdf_cnt += 1
        else:
            warning_pdf_cnt += 1

        warnings_str = " | ".join(extract_res["warnings"]) if extract_res["warnings"] else "None"

        pdf_validation_rows.append({
            "case_id": case_id_val,
            "title": title_val,
            "year": yr,
            "local_pdf_path": pdf_path,
            "file_size_mb": file_size_mb,
            "page_count": extract_res["page_count"],
            "pages_with_text": extract_res["pages_with_text"],
            "pages_without_text": extract_res["pages_without_text"],
            "text_available": extract_res["pages_with_text"] > 0,
            "status": extract_res["status"],
            "warnings": warnings_str
        })

        text_validation_rows.append({
            "case_id": case_id_val,
            "year": yr,
            "title": title_val,
            "page_count": extract_res["page_count"],
            "extracted_characters": extract_res["extracted_characters"],
            "extracted_words": extract_res["extracted_words"],
            "pages_with_text": extract_res["pages_with_text"],
            "pages_with_no_text": extract_res["pages_without_text"],
            "empty_page_count": extract_res["pages_without_text"],
            "extraction_status": extract_res["status"],
            "warnings": warnings_str
        })

    pdf_val_df = pd.DataFrame(pdf_validation_rows)
    pdf_val_path = os.path.join(reports_dir, "pdf_validation_2023_2025.csv")
    pdf_val_df.to_csv(pdf_val_path, index=False)

    text_val_df = pd.DataFrame(text_validation_rows)
    text_val_path = os.path.join(reports_dir, "text_extraction_validation_2023_2025.csv")
    text_val_df.to_csv(text_val_path, index=False)

    # Task 9: Sample Quality Report
    task9_generate_quality_report(pdf_val_df, text_val_df, text_dir, reports_dir)

    # Compute Total Storage Used
    total_pdf_bytes = 0
    for root, _, files in os.walk(judgments_dir):
        for f in files:
            total_pdf_bytes += os.path.getsize(os.path.join(root, f))

    total_txt_bytes = 0
    for root, _, files in os.walk(text_dir):
        for f in files:
            total_txt_bytes += os.path.getsize(os.path.join(root, f))

    total_storage_mb = round((total_pdf_bytes + total_txt_bytes) / (1024 * 1024), 2)

    # Task 13: Final Summary Print
    print("\n" + "=" * 60)
    print("PHASE 2 COMPLETE")
    print("=" * 60)
    print(f"\nTotal metadata records:\n{total_metadata_records}")
    print(f"\nPDFs found:\n{downloaded_cnt}")
    print(f"\nPDFs downloaded:\n{downloaded_cnt}")
    print(f"\nDownload failures:\n{fail_cnt}")
    print(f"\nPDFs successfully validated:\n{valid_pdf_cnt}")
    print(f"\nPDFs with extraction warnings:\n{warning_pdf_cnt}")
    print(f"\nTXT files created:\n{created_txt_cnt}")
    print(f"\nPages with possible missing/table content:\n{table_content_pages_total}")
    print(f"\nTotal storage used:\n{total_storage_mb} MB (PDFs: {round(total_pdf_bytes/(1024*1024),2)} MB, TXT: {round(total_txt_bytes/(1024*1024),2)} MB)")
    print("\nReports created:")
    print("- data/reports/pdf_path_analysis.md")
    print("- data/reports/pdf_size_estimate.json")
    print("- data/processed/pdf_manifest_2023_2025.csv")
    print("- data/reports/pdf_validation_2023_2025.csv")
    print("- data/reports/text_extraction_validation_2023_2025.csv")
    print("- data/reports/extraction_quality_report.md")

    print("\nNext phase:")
    print("LEGAL DOCUMENT STRUCTURING")
    print("\nThe next phase will extract/annotate:")
    print("- Parties")
    print("- Facts")
    print("- Issues")
    print("- Arguments")
    print("- Evidence")
    print("- Reasoning")
    print("- Decision")
    print("- Statutes")
    print("- Cited Cases")
    print("\nDo NOT start the next phase automatically.")
    print("=" * 60)


def task9_generate_quality_report(pdf_val_df, text_val_df, text_dir, reports_dir):
    """TASK 9: Generate extraction_quality_report.md with 10 sample cases."""
    merged = pd.merge(pdf_val_df, text_val_df, on=["case_id", "year", "title"])
    
    sample_2023 = merged[merged["year"] == "2023"].head(4)
    sample_2024 = merged[merged["year"] == "2024"].head(3)
    sample_2025 = merged[merged["year"] == "2025"].head(3)

    sample_df = pd.concat([sample_2023, sample_2024, sample_2025], ignore_index=True)

    md = """# LawLingo: Text Extraction Quality Audit Report

This report evaluates text extraction quality across 10 sample judgment cases (4 from 2023, 3 from 2024, and 3 from 2025).

---

## Summary Table of Sample Cases

| Case ID | Year | Title | Pages | PDF Size (MB) | Extracted Chars | Extracted Words | Text Pages | Warnings |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

    for _, r in sample_df.iterrows():
        t_short = (r["title"][:35] + "...") if len(r["title"]) > 35 else r["title"]
        md += f"| `{r['case_id']}` | {r['year']} | {t_short} | {r['page_count_x']} | {r['file_size_mb']} | {r['extracted_characters']:,} | {r['extracted_words']:,} | {r['pages_with_text_x']} | {r['warnings_x']} |\n"

    md += "\n---\n\n## Extracted Text Previews (First 25 Lines per Sample Case)\n"

    for idx, r in sample_df.iterrows():
        safe_name = make_safe_filename(r["case_id"])
        txt_path = os.path.join(text_dir, f"{safe_name}.txt")
        preview_lines = []
        if os.path.exists(txt_path):
            with open(txt_path, "r", encoding="utf-8") as f:
                lines = f.readlines()
                preview_lines = [line.strip() for line in lines[:25]]
        preview_text = "\n".join(preview_lines)

        md += f"""
### Sample Case {idx + 1}: `{r['case_id']}` ({r['year']})
- **Full Title**: {r['title']}
- **Page Count**: {r['page_count_x']}
- **Character Count**: {r['extracted_characters']:,}
- **Word Count**: {r['extracted_words']:,}

```text
{preview_text}
```
"""

    out_md_path = os.path.join(reports_dir, "extraction_quality_report.md")
    with open(out_md_path, "w", encoding="utf-8") as f:
        f.write(md)

    print(f"[Task 9] Quality report written -> {out_md_path}")


if __name__ == "__main__":
    main()
