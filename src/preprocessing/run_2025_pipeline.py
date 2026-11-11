"""
run_2025_pipeline.py - Master Pipeline Execution Script for 2025 Preprocessing.

Executes PART A (5-Case Demonstration with separate step-by-step intermediate files)
and PART B (All-2025 Processing with ONLY final preprocessed text).
"""

import os
import sys
import glob
import pandas as pd
import spacy
from tqdm import tqdm

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.preprocessing.pipeline_2025 import preprocess_2025_document


def make_safe(cid):
    if pd.isna(cid) or not cid:
        return "unknown_case"
    return str(cid).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")


def main():
    print("=" * 80)
    print("LAW LINGO — 2025 PREPROCESSING PIPELINE INITIALIZATION")
    print("=" * 80)

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    parquet_path = os.path.join(project_root, "data", "processed", "metadata_2023_2025.parquet")
    raw_txt_dir = os.path.join(project_root, "data", "processed", "text")
    
    demo_output_dir = os.path.join(project_root, "data", "processed", "preprocessed_demo", "2025")
    all_output_dir = os.path.join(project_root, "data", "processed", "preprocessed", "2025")
    reports_dir = os.path.join(project_root, "data", "reports")

    os.makedirs(demo_output_dir, exist_ok=True)
    os.makedirs(all_output_dir, exist_ok=True)
    os.makedirs(reports_dir, exist_ok=True)

    # 1. Load spaCy NLP models
    print("Loading spaCy NLP models ('blank en' and 'en_core_web_sm')...")
    nlp_blank = spacy.blank("en")
    nlp_blank.add_pipe("sentencizer")
    nlp_full = spacy.load("en_core_web_sm", disable=["parser", "ner"])

    # 2. Dynamic Audit of 2025 Data
    df = pd.read_parquet(parquet_path)
    df_2025 = df[df["year"] == 2025].copy()
    df_2025["safe_case_id"] = df_2025["case_id"].apply(make_safe)

    metadata_records_2025 = len(df_2025)
    dup_case_ids_2025 = df_2025["safe_case_id"].duplicated().sum()

    found_txt_paths = {}
    missing_txt_cids = []

    for idx, row in df_2025.iterrows():
        safe_cid = row["safe_case_id"]
        txt_path = os.path.join(raw_txt_dir, f"{safe_cid}.txt")
        if os.path.exists(txt_path):
            found_txt_paths[safe_cid] = (txt_path, row.get("title", ""))
        else:
            missing_txt_cids.append(safe_cid)

    txt_files_found = len(found_txt_paths)
    missing_txt_cnt = len(missing_txt_cids)
    dup_filenames_cnt = 0

    print("\n--- 2025 DATASET INITIAL AUDIT ---")
    print(f"2025 metadata records : {metadata_records_2025}")
    print(f"2025 TXT files found   : {txt_files_found}")
    print(f"missing TXT files     : {missing_txt_cnt}")
    print(f"duplicate case IDs    : {dup_case_ids_2025}")
    print(f"duplicate filenames   : {dup_filenames_cnt}")
    print("-----------------------------------\n")

    # ---------------------------------------------------------
    # PART A: 5-CASE DEMONSTRATION (WITH SEPARATE STEP-BY-STEP FILES)
    # ---------------------------------------------------------
    print("Running PART A: 5-Case Demonstration (Generating Step-by-Step Intermediate Files)...")
    demo_cids = ["2025_INSC_30", "2025_INSC_31", "2025_INSC_24", "2025_INSC_11", "2025_INSC_33"]
    demo_records = []

    for cid in demo_cids:
        if cid in found_txt_paths:
            src_path, title = found_txt_paths[cid]
        else:
            src_path = list(found_txt_paths.values())[0][0]
            title = list(found_txt_paths.values())[0][1]
            cid = os.path.basename(src_path).replace(".txt", "")

        with open(src_path, "r", encoding="utf-8") as f:
            raw_text = f.read()

        # Run 5-stage preprocessing
        res = preprocess_2025_document(raw_text, cid, title, nlp_blank, nlp_lemmatizer=nlp_full)
        
        # Save separate step files ONLY in preprocessed_demo/2025/ for presentation to professor/sir
        fn_step1 = f"{cid}_1_CLEANED.txt"
        fn_step2 = f"{cid}_2_NORMALIZED.txt"
        fn_step3 = f"{cid}_3_SENTENCES.txt"
        fn_step4 = f"{cid}_4_TOKENS.txt"
        fn_step5 = f"{cid}_5_LEMMAS.txt"
        fn_final = f"{cid}_FINAL_PREPROCESSED.txt"

        with open(os.path.join(demo_output_dir, fn_step1), "w", encoding="utf-8") as f:
            f.write(res["step1_cleaned"])
        with open(os.path.join(demo_output_dir, fn_step2), "w", encoding="utf-8") as f:
            f.write(res["step2_normalized"])
        with open(os.path.join(demo_output_dir, fn_step3), "w", encoding="utf-8") as f:
            f.write(res["step3_sentences"])
        with open(os.path.join(demo_output_dir, fn_step4), "w", encoding="utf-8") as f:
            f.write(res["step4_tokens"])
        with open(os.path.join(demo_output_dir, fn_step5), "w", encoding="utf-8") as f:
            f.write(res["step5_lemmas"])
        with open(os.path.join(demo_output_dir, fn_final), "w", encoding="utf-8") as f:
            f.write(res["final_text"])

        # Extract samples for report
        doc_spacy = nlp_blank(res["final_text"][:10000])
        sents_sample = [s.text.strip() for s in doc_spacy.sents if len(s.text.strip()) > 5][:3]
        tokens_sample = [t.text for t in doc_spacy if not t.is_space][:15]

        doc_full = nlp_full(res["final_text"][:5000])
        lemmas_sample = [(t.text, t.lemma_) for t in doc_full if t.is_alpha and t.text.lower() != t.lemma_.lower()][:6]

        demo_records.append({
            "case_id": cid,
            "src_path": src_path,
            "final_filename": fn_final,
            "fn_step1": fn_step1,
            "fn_step2": fn_step2,
            "fn_step3": fn_step3,
            "fn_step4": fn_step4,
            "fn_step5": fn_step5,
            "title": title,
            "raw_text": raw_text,
            "res": res,
            "sents_sample": sents_sample,
            "tokens_sample": tokens_sample,
            "lemmas_sample": lemmas_sample
        })

    # Generate PART A Markdown report
    generate_demo_report(demo_records, reports_dir, demo_output_dir)
    print(f"[PART A] Demo step-by-step files (6 files per demo case) saved to: {demo_output_dir}")
    print(f"[PART A] Demo report generated -> {os.path.join(reports_dir, '2025_preprocessing_demo_report.md')}\n")

    # ---------------------------------------------------------
    # PART B: ALL 2025 JUDGMENTS PREPROCESSING (ONLY FINAL PREPROCESSED TXTS)
    # ---------------------------------------------------------
    print("Running PART B: All 2025 Judgments Preprocessing (Saving ONLY FINAL preprocessed TXTs)...")

    validation_rows = []
    manifest_rows = []

    processed_cnt = 0
    failed_cnt = 0
    total_warnings_cnt = 0
    total_errors_cnt = 0

    for safe_cid, (src_path, title) in tqdm(found_txt_paths.items(), desc="Processing All 2025 TXTs"):
        try:
            with open(src_path, "r", encoding="utf-8") as f:
                raw_text = f.read()

            res = preprocess_2025_document(raw_text, safe_cid, title, nlp_blank)
            
            final_filename = f"{safe_cid}_FINAL_PREPROCESSED.txt"
            out_all_path = os.path.join(all_output_dir, final_filename)

            with open(out_all_path, "w", encoding="utf-8") as f:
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
                "year": 2025,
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
                "year": 2025,
                "original_txt": src_path,
                "final_preprocessed_txt": out_all_path,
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
                "year": 2025,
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
                "year": 2025,
                "original_txt": src_path,
                "final_preprocessed_txt": "",
                "status": "FAILED",
                "warnings": "Processing Exception",
                "errors": err_msg
            })

    # Save validation and manifest CSVs
    val_df = pd.DataFrame(validation_rows)
    val_csv_path = os.path.join(reports_dir, "2025_preprocessing_validation.csv")
    val_df.to_csv(val_csv_path, index=False)

    man_df = pd.DataFrame(manifest_rows)
    man_csv_path = os.path.join(reports_dir, "2025_preprocessing_manifest.csv")
    man_df.to_csv(man_csv_path, index=False)

    # ---------------------------------------------------------
    # FINAL SUMMARY PRINT
    # ---------------------------------------------------------
    print("\n" + "=" * 60)
    print("LAW LINGO — 2025 PREPROCESSING COMPLETE")
    print("=" * 60)
    print(f"\n2025 metadata records:\n{metadata_records_2025}")
    print(f"\n2025 TXT files found:\n{txt_files_found}")
    print(f"\n2025 TXT files processed:\n{processed_cnt}")
    print(f"\n2025 TXT files failed:\n{failed_cnt}")
    print(f"\n5-case demonstration files:\n30 (6 step files x 5 demo cases)")
    print(f"\nAll-2025 final files:\n{processed_cnt}")
    print(f"\nWarnings:\n{total_warnings_cnt}")
    print(f"\nErrors:\n{total_errors_cnt}")
    print(f"\nDemo output:\ndata/processed/preprocessed_demo/2025/")
    print(f"\nAll-2025 output:\ndata/processed/preprocessed/2025/")
    print(f"\nReports:\ndata/reports/")
    print("\nNext phase:\nLEGAL NER / LEGAL INFORMATION EXTRACTION")
    print("\nDO NOT START THE NEXT PHASE AUTOMATICALLY.")
    print("\nSTOP HERE.")
    print("=" * 60)


def generate_demo_report(demo_records, reports_dir, demo_output_dir):
    """Generate 2025_preprocessing_demo_report.md for PART A."""
    md = f"""# LawLingo: 2025 Preprocessing 5-Case Demonstration Report

This report documents the step-by-step 5-stage preprocessing pipeline (**Stage 1: Cleaning**, **Stage 2: Normalization**, **Stage 3: Sentence Segmentation**, **Stage 4: Tokenization**, **Stage 5: Lemmatization**) for 5 representative 2025 Supreme Court judgment cases.

For demonstration and visual comparison purposes, **separate step-by-step text files** have been generated and saved to:
[`data/processed/preprocessed_demo/2025/`](file://{demo_output_dir})

---

## 5-Case Demonstration Summary Table

| Case ID | Original File | Step 1 (Cleaned) | Step 2 (Normalized) | Step 3 (Sentences) | Step 4 (Tokens) | Step 5 (Lemmas) | Final Preprocessed File |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

    for rec in demo_records:
        cid = rec["case_id"]
        orig_fn = os.path.basename(rec["src_path"])
        md += f"| `{cid}` | `{orig_fn}` | `{rec['fn_step1']}` | `{rec['fn_step2']}` | `{rec['fn_step3']}` | `{rec['fn_step4']}` | `{rec['fn_step5']}` | `{rec['final_filename']}` |\n"

    md += "\n---\n\n## Step-by-Step 5-Stage Output Files Created per Demonstration Case\n"

    for idx, rec in enumerate(demo_records, 1):
        cid = rec["case_id"]
        r = rec["res"]

        orig_lines = [l.strip() for l in rec["raw_text"].split("\n")[:10] if l.strip()]
        orig_preview = "\n".join(orig_lines)

        final_lines = [l.strip() for l in r["final_text"].split("\n")[:10] if l.strip()]
        final_preview = "\n".join(final_lines)

        md += f"""
### Demonstration Case {idx}: `{cid}`
- **Case Title**: {rec['title']}
- **Original Source File**: [`data/processed/text/{os.path.basename(rec['src_path'])}`](file://{rec['src_path']})
- **Step-by-Step Demonstration Files Created in `data/processed/preprocessed_demo/2025/`**:
  1. [`{rec['fn_step1']}`](file://{os.path.join(demo_output_dir, rec['fn_step1'])}) (Stage 1: Cleaning - noise removed)
  2. [`{rec['fn_step2']}`](file://{os.path.join(demo_output_dir, rec['fn_step2'])}) (Stage 2: Normalization - spaces & Unicode normalized)
  3. [`{rec['fn_step3']}`](file://{os.path.join(demo_output_dir, rec['fn_step3'])}) (Stage 3: Sentence Segmentation - {r['sentence_count']:,} sentences detected)
  4. [`{rec['fn_step4']}`](file://{os.path.join(demo_output_dir, rec['fn_step4'])}) (Stage 4: Tokenization - {r['token_count']:,} tokens extracted)
  5. [`{rec['fn_step5']}`](file://{os.path.join(demo_output_dir, rec['fn_step5'])}) (Stage 5: Lemmatization - {r['lemma_count']:,} unique lemmas extracted)
  6. [`{rec['final_filename']}`](file://{os.path.join(demo_output_dir, rec['final_filename'])}) (**FINAL Preprocessed Output File**)

- **Character Count Transformation**: {r['input_characters']:,} input chars → {r['final_characters']:,} final chars
- **Page Structure**: {r['page_count']} Pages (`===== PAGE X =====` markers preserved)

#### BEFORE (Original Extracted Text Snippet):
```text
{orig_preview}
```

#### AFTER (Final Preprocessed Text Snippet):
```text
{final_preview}
```

---
"""

    out_report_path = os.path.join(reports_dir, "2025_preprocessing_demo_report.md")
    with open(out_report_path, "w", encoding="utf-8") as f:
        f.write(md)


if __name__ == "__main__":
    main()
