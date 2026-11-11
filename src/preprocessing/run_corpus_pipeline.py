"""
run_corpus_pipeline.py - Preprocessing Execution Script for 2023 and 2024 Legal Judgments.

Applies the 5-stage preprocessing pipeline (Cleaning -> Normalization -> Sentence Segmentation -> Tokenization -> Lemmatization)
to all available 2023 and 2024 judgments in data/processed/text/.
Saves final preprocessed files to:
- data/processed/preprocessed/2023/
- data/processed/preprocessed/2024/
"""

import os
import sys
import pandas as pd
import spacy
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.pipeline_2025 import preprocess_2025_document


def make_safe(cid):
    if pd.isna(cid) or not cid:
        return "unknown_case"
    return str(cid).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")


def process_year(year, df_year, raw_text_dir, preprocessed_base_dir, reports_dir, nlp_blank):
    print(f"\n" + "=" * 60)
    print(f"PROCESSING {year} LEGAL JUDGMENTS ({len(df_year)} metadata records)")
    print("=" * 60)

    out_dir = os.path.join(preprocessed_base_dir, str(year))
    os.makedirs(out_dir, exist_ok=True)

    found_txt_paths = {}
    missing_txt_cids = []

    for idx, row in df_year.iterrows():
        safe_cid = row["safe_case_id"]
        txt_path = os.path.join(raw_text_dir, f"{safe_cid}.txt")
        if os.path.exists(txt_path):
            found_txt_paths[safe_cid] = (txt_path, row.get("title", ""))
        else:
            missing_txt_cids.append(safe_cid)

    print(f"[{year}] TXT files found   : {len(found_txt_paths)}")
    print(f"[{year}] Missing TXT files : {len(missing_txt_cids)}")
    if missing_txt_cids:
        print(f"[{year}] Missing CIDs      : {missing_txt_cids}")

    validation_rows = []
    manifest_rows = []

    processed_cnt = 0
    failed_cnt = 0
    total_warnings_cnt = 0
    total_errors_cnt = 0

    for safe_cid, (src_path, title) in tqdm(found_txt_paths.items(), desc=f"Processing {year} TXTs"):
        try:
            with open(src_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            res = preprocess_2025_document(raw_text, safe_cid, title, nlp_blank)

            final_filename = f"{safe_cid}_FINAL_PREPROCESSED.txt"
            out_file_path = os.path.join(out_dir, final_filename)

            with open(out_file_path, "w", encoding="utf-8") as f:
                f.write(res["final_text"])

            processed_cnt += 1
            if res["warnings"]:
                total_warnings_cnt += len(res["warnings"])
            if res["errors"]:
                total_errors_cnt += len(res["errors"])

            warn_str = " | ".join(res["warnings"]) if res["warnings"] else "None"
            err_str = " | ".join(res["errors"]) if res["errors"] else "None"

            validation_rows.append({
                "case_id": safe_cid,
                "original_filename": os.path.basename(src_path),
                "final_filename": final_filename,
                "year": year,
                "input_characters": res["input_characters"],
                "final_characters": res["final_characters"],
                "page_count": res["page_count"],
                "final_page_marker_count": res["final_page_marker_count"],
                "sentence_count": res["sentence_count"],
                "token_count": res["token_count"],
                "lemma_count": res["lemma_count"],
                "warnings": warn_str,
                "errors": err_str,
                "status": res["status"]
            })

            manifest_rows.append({
                "case_id": safe_cid,
                "year": year,
                "original_txt": src_path,
                "final_preprocessed_txt": out_file_path,
                "status": res["status"],
                "warnings": warn_str,
                "errors": err_str
            })

        except Exception as e:
            failed_cnt += 1
            total_errors_cnt += 1
            err_msg = str(e)
            validation_rows.append({
                "case_id": safe_cid,
                "original_filename": os.path.basename(src_path),
                "final_filename": "",
                "year": year,
                "input_characters": 0,
                "final_characters": 0,
                "page_count": 0,
                "final_page_marker_count": 0,
                "sentence_count": 0,
                "token_count": 0,
                "lemma_count": 0,
                "warnings": "Processing Exception",
                "errors": err_msg,
                "status": "FAILED"
            })

            manifest_rows.append({
                "case_id": safe_cid,
                "year": year,
                "original_txt": src_path,
                "final_preprocessed_txt": "",
                "status": "FAILED",
                "warnings": "Processing Exception",
                "errors": err_msg
            })

    # Save validation CSV
    val_df = pd.DataFrame(validation_rows)
    val_csv_path = os.path.join(reports_dir, f"{year}_preprocessing_validation.csv")
    val_df.to_csv(val_csv_path, index=False)
    print(f"[{year}] Validation report saved -> {val_csv_path}")

    return processed_cnt, failed_cnt, total_warnings_cnt, total_errors_cnt, manifest_rows, val_df


def main():
    print("=" * 80)
    print("LAW LINGO — 2023 & 2024 PREPROCESSING PIPELINE INITIALIZATION")
    print("=" * 80)

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    parquet_path = os.path.join(project_root, "data", "processed", "metadata_2023_2025.parquet")
    raw_text_dir = os.path.join(project_root, "data", "processed", "text")
    preprocessed_base_dir = os.path.join(project_root, "data", "processed", "preprocessed")
    reports_dir = os.path.join(project_root, "data", "reports")

    os.makedirs(reports_dir, exist_ok=True)

    print("Loading spaCy NLP model ('blank en' with sentencizer)...")
    nlp_blank = spacy.blank("en")
    nlp_blank.add_pipe("sentencizer")

    df = pd.read_parquet(parquet_path)
    df["safe_case_id"] = df["case_id"].apply(make_safe)

    years_to_process = [2023, 2024]
    all_manifest_rows = []
    all_val_dfs = []

    summary_stats = {}

    for year in years_to_process:
        df_year = df[df["year"] == year].copy()
        proc_cnt, fail_cnt, warn_cnt, err_cnt, man_rows, val_df = process_year(
            year, df_year, raw_text_dir, preprocessed_base_dir, reports_dir, nlp_blank
        )
        all_manifest_rows.extend(man_rows)
        all_val_dfs.append(val_df)
        summary_stats[year] = {
            "metadata_records": len(df_year),
            "processed": proc_cnt,
            "failed": fail_cnt,
            "warnings": warn_cnt,
            "errors": err_cnt
        }

    # Include 2025 existing validation if present for combined corpus summary
    val_2025_path = os.path.join(reports_dir, "2025_preprocessing_validation.csv")
    if os.path.exists(val_2025_path):
        val_2025_df = pd.read_csv(val_2025_path)
        all_val_dfs.append(val_2025_df)
        df_2025_meta = df[df["year"] == 2025]
        summary_stats[2025] = {
            "metadata_records": len(df_2025_meta),
            "processed": len(val_2025_df[val_2025_df["status"] != "FAILED"]),
            "failed": len(val_2025_df[val_2025_df["status"] == "FAILED"]),
            "warnings": val_2025_df["warnings"].ne("None").sum(),
            "errors": val_2025_df["errors"].ne("None").sum()
        }

    # Combined corpus validation dataframe
    combined_val_df = pd.concat(all_val_dfs, ignore_index=True)
    combined_val_path = os.path.join(reports_dir, "corpus_2023_2025_preprocessing_validation.csv")
    combined_val_df.to_csv(combined_val_path, index=False)

    # Generate Markdown Summary Report for 2023-2025 Corpus Preprocessing
    md_content = f"""# LawLingo: 2023–2025 Full Corpus Preprocessing Summary Report

This report summarizes the execution of the 5-stage preprocessing pipeline (**Stage 1: Cleaning**, **Stage 2: Normalization**, **Stage 3: Sentence Segmentation**, **Stage 4: Tokenization**, **Stage 5: Lemmatization**) across the complete Indian Supreme Court judgment dataset (2023–2025).

---

## Preprocessing Overview by Year

| Year | Metadata Records | TXT Files Processed | Failed Files | Warnings | Output Directory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **2023** | {summary_stats.get(2023, {}).get('metadata_records', 0)} | {summary_stats.get(2023, {}).get('processed', 0)} | {summary_stats.get(2023, {}).get('failed', 0)} | {summary_stats.get(2023, {}).get('warnings', 0)} | [`data/processed/preprocessed/2023/`](file://{os.path.join(preprocessed_base_dir, '2023')}) |
| **2024** | {summary_stats.get(2024, {}).get('metadata_records', 0)} | {summary_stats.get(2024, {}).get('processed', 0)} | {summary_stats.get(2024, {}).get('failed', 0)} | {summary_stats.get(2024, {}).get('warnings', 0)} | [`data/processed/preprocessed/2024/`](file://{os.path.join(preprocessed_base_dir, '2024')}) |
| **2025** | {summary_stats.get(2025, {}).get('metadata_records', 0)} | {summary_stats.get(2025, {}).get('processed', 0)} | {summary_stats.get(2025, {}).get('failed', 0)} | {summary_stats.get(2025, {}).get('warnings', 0)} | [`data/processed/preprocessed/2025/`](file://{os.path.join(preprocessed_base_dir, '2025')}) |
| **TOTAL** | **{sum(s.get('metadata_records', 0) for s in summary_stats.values())}** | **{sum(s.get('processed', 0) for s in summary_stats.values())}** | **{sum(s.get('failed', 0) for s in summary_stats.values())}** | **{sum(s.get('warnings', 0) for s in summary_stats.values())}** | [`data/processed/preprocessed/`](file://{preprocessed_base_dir}) |

---

## Total Statistics Across Complete 2023–2025 Preprocessed Corpus

- **Total Preprocessed Judgments**: {len(combined_val_df):,} files
- **Total Input Characters**: {combined_val_df['input_characters'].sum():,}
- **Total Final Preprocessed Characters**: {combined_val_df['final_characters'].sum():,}
- **Total Sentences Segmented**: {combined_val_df['sentence_count'].sum():,}
- **Total Tokens Extracted**: {combined_val_df['token_count'].sum():,}
- **Validation Report CSV**: [`data/reports/corpus_2023_2025_preprocessing_validation.csv`](file://{combined_val_path})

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
"""

    summary_md_path = os.path.join(reports_dir, "corpus_2023_2025_preprocessing_summary.md")
    with open(summary_md_path, "w", encoding="utf-8") as f:
        f.write(md_content)

    print("\n" + "=" * 80)
    print("LAW LINGO — 2023 & 2024 PREPROCESSING COMPLETE")
    print("=" * 80)
    print(f"2023 Processed: {summary_stats.get(2023, {}).get('processed', 0)} files")
    print(f"2024 Processed: {summary_stats.get(2024, {}).get('processed', 0)} files")
    print(f"Total 2023–2025 Preprocessed Corpus: {len(combined_val_df):,} files")
    print(f"Summary Report: {summary_md_path}")
    print(f"Combined Validation CSV: {combined_val_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
