"""
download_2025_only.py - Standalone Pipeline for 2025 Indian Supreme Court Judgments.

Downloads and extracts the complete 2025 Supreme Court judgment dataset:
- Metadata: 897 judgments
- PDF collection: data/raw/judgments/2025/
- Text extraction: data/processed/text/2025/ (with page markers ===== PAGE X =====)
- Quality & validation report: data/reports/summary_2025.md
"""

import os
import sys
import glob
import tarfile
import subprocess
import pandas as pd
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.extract_text import extract_pdf_text


def make_safe_filename(case_id):
    """Clean case_id string for safe filesystem filename."""
    if pd.isna(case_id) or not case_id:
        return "unknown_case"
    return str(case_id).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")


def main():
    print("=" * 80)
    print("LawLingo: 2025 Judgment Dataset Pipeline")
    print("=" * 80)

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    raw_metadata_path = os.path.join(project_root, "data", "raw", "metadata", "metadata_2025.parquet")
    raw_judgments_2025_dir = os.path.join(project_root, "data", "raw", "judgments", "2025")
    processed_text_2025_dir = os.path.join(project_root, "data", "processed", "text")
    reports_dir = os.path.join(project_root, "data", "reports")

    os.makedirs(raw_judgments_2025_dir, exist_ok=True)
    os.makedirs(processed_text_2025_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Download 2025 metadata parquet if not present
    if not os.path.exists(raw_metadata_path):
        print(f"Downloading 2025 metadata parquet...")
        s3_meta_uri = "s3://indian-supreme-court-judgments/metadata/parquet/year=2025/metadata.parquet"
        subprocess.run(["aws", "s3", "cp", s3_meta_uri, raw_metadata_path, "--no-sign-request"], check=True)

    df_2025 = pd.read_parquet(raw_metadata_path)
    df_2025["year"] = 2025
    total_records_2025 = len(df_2025)
    print(f"Loaded 2025 metadata: {total_records_2025} judgments.")

    # 2. Download 2025 english.tar archive from AWS Open Data
    s3_tar_uri = "s3://indian-supreme-court-judgments/data/tar/year=2025/english/english.tar"
    tar_local_path = os.path.join(raw_judgments_2025_dir, "english.tar")

    existing_pdfs = glob.glob(os.path.join(raw_judgments_2025_dir, "*.pdf"))
    if len(existing_pdfs) < 700:
        print(f"Downloading 2025 PDF archive ({s3_tar_uri})...")
        subprocess.run(["aws", "s3", "cp", s3_tar_uri, tar_local_path, "--no-sign-request"], check=True)

        print(f"Extracting 2025 judgment PDFs...")
        with tarfile.open(tar_local_path, "r:*") as tar:
            tar.extractall(path=raw_judgments_2025_dir)

        if os.path.exists(tar_local_path):
            os.remove(tar_local_path)
    else:
        print(f"2025 PDFs already present locally ({len(existing_pdfs)} files).")

    # 3. Rename raw PDFs to safe case_id filenames & perform text extraction
    downloaded_cnt = 0
    extracted_txt_cnt = 0
    total_pages = 0
    total_words = 0
    table_pages_cnt = 0

    manifest_2025_rows = []

    print("\nProcessing 2025 PDFs and extracting text page-by-page...")
    for idx, row in tqdm(df_2025.iterrows(), total=len(df_2025), desc="2025 Pipeline"):
        case_id = str(row.get("case_id", ""))
        safe_name = make_safe_filename(case_id)
        path_val = str(row.get("path", "")).strip()

        raw_pdf_name = f"{path_val}_EN.pdf"
        candidate_raw = os.path.join(raw_judgments_2025_dir, raw_pdf_name)
        target_pdf = os.path.join(raw_judgments_2025_dir, f"{safe_name}.pdf")

        if os.path.exists(candidate_raw):
            os.rename(candidate_raw, target_pdf)

        pdf_exists = os.path.exists(target_pdf)
        txt_path = os.path.join(processed_text_2025_dir, f"{safe_name}.txt")

        if pdf_exists:
            downloaded_cnt += 1
            res = extract_pdf_text(target_pdf, txt_path)
            if os.path.exists(txt_path):
                extracted_txt_cnt += 1
            total_pages += res["page_count"]
            total_words += res["extracted_words"]
            table_pages_cnt += len(res["table_pages"])
            status = res["status"]
        else:
            status = "DOWNLOAD_FAILED"
            res = {"page_count": 0, "extracted_characters": 0, "extracted_words": 0}

        manifest_2025_rows.append({
            "case_id": case_id,
            "title": row.get("title", ""),
            "petitioner": row.get("petitioner", ""),
            "respondent": row.get("respondent", ""),
            "judge": row.get("judge", ""),
            "citation": row.get("citation", ""),
            "decision_date": row.get("decision_date", ""),
            "court": row.get("court", ""),
            "year": 2025,
            "path": path_val,
            "local_pdf_path": target_pdf if pdf_exists else "",
            "local_txt_path": txt_path if pdf_exists else "",
            "page_count": res["page_count"],
            "word_count": res["extracted_words"],
            "status": status
        })

    manifest_2025_df = pd.DataFrame(manifest_2025_rows)
    manifest_2025_path = os.path.join(reports_dir, "manifest_2025_only.csv")
    manifest_2025_df.to_csv(manifest_2025_path, index=False)

    # 4. Generate 2025 Summary Report Markdown
    generate_2025_markdown_report(manifest_2025_df, reports_dir, downloaded_cnt, extracted_txt_cnt, total_pages, total_words)

    # 5. Print final terminal summary
    print("\n" + "=" * 60)
    print("2025 DATASET COLLECTION & EXTRACTION COMPLETE")
    print("=" * 60)
    print(f"Total 2025 Metadata Records : {total_records_2025}")
    print(f"Downloaded 2025 PDFs       : {downloaded_cnt}")
    print(f"Extracted 2025 TXT Files   : {extracted_txt_cnt}")
    print(f"Total Extracted Pages      : {total_pages:,}")
    print(f"Total Extracted Words      : {total_words:,}")
    print(f"Pages with Tables/Images   : {table_pages_cnt:,}")
    print(f"Manifest exported          : {manifest_2025_path}")
    print(f"Summary Report exported    : {os.path.join(reports_dir, 'summary_2025.md')}")
    print("=" * 60)


def generate_2025_markdown_report(df_2025, reports_dir, pdf_cnt, txt_cnt, total_pages, total_words):
    report_md = f"""# LawLingo: 2025 Indian Supreme Court Dataset Summary

## Overview
- **Year**: 2025
- **Total Metadata Records**: **{len(df_2025):,}**
- **PDF Judgments Downloaded**: **{pdf_cnt:,}**
- **Complete Text Files Extracted**: **{txt_cnt:,}**
- **Total Document Pages**: **{total_pages:,}**
- **Total Extracted Words**: **{total_words:,}**

---

## 2025 Sample Case Record Previews

| Case ID | Title | Citation | Decision Date | Pages | Word Count | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for _, r in df_2025.head(10).iterrows():
        t_short = (r['title'][:40] + "...") if len(r['title']) > 40 else r['title']
        report_md += f"| `{r['case_id']}` | {t_short} | `{r['citation']}` | {r['decision_date']} | {r['page_count']} | {r['word_count']:,} | {r['status']} |\n"

    report_md += """
---

## Storage Structure for 2025
- **Raw PDFs**: `data/raw/judgments/2025/`
- **Extracted Text**: `data/processed/text/2025/`
- **2025 Manifest**: `data/reports/manifest_2025_only.csv`
- **2025 Summary**: `data/reports/summary_2025.md`
"""

    out_path = os.path.join(reports_dir, "summary_2025.md")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(report_md)


if __name__ == "__main__":
    main()
