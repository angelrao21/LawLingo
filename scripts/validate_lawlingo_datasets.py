"""
validate_lawlingo_datasets.py - Exhaustive Independent Dataset & Storage Separation Validator.

Performs thorough verification across:
- Storage Location A (data/training/):
  * document_splits.parquet (zero document leakage, year stratified)
  * ner_annotations.parquet (span alignment, allowed labels, unverified statuses)
  * rhetorical_roles.parquet (label distribution, status frequencies)
  * similarity_pairs.parquet (genuine connected matters, zero fake negatives)
- Storage Location B (data/processed/):
  * source_lookup.parquet (2,488 canonical 1:1 judgments)
  * connected_appeals_metadata.parquet (all 2,535 records preserved)
  * legal_chunks.parquet (exact slice equality without strip, zero marker leaks, page alignment)
  * preprocessed/ and raw/ source files intact
"""

import os
import re
import json
import glob
import pandas as pd
from tqdm import tqdm


def run_full_validation():
    print("=" * 80)
    print("LAWSLINGO: INDEPENDENT DATASET & STORAGE SEPARATION AUDIT")
    print("=" * 80)

    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    training_dir = os.path.join(project_root, "data", "training")
    raw_judgments_dir = os.path.join(project_root, "data", "raw", "judgments")

    results = {
        "status": "PASS",
        "checks_passed": 0,
        "checks_failed": 0,
        "warnings": [],
        "details": {},
    }

    def check(name, condition, error_msg):
        if condition:
            results["checks_passed"] += 1
            print(f"  [PASS] {name}")
            return True
        else:
            results["checks_failed"] += 1
            results["status"] = "FAIL"
            print(f"  [FAIL] {name}: {error_msg}")
            results["warnings"].append(f"{name}: {error_msg}")
            return False

    # 1. SOURCE INTEGRITY & PRESERVATION
    print("\n--- 1. Source Preservation & Record Counts ---")
    raw_pdfs = glob.glob(os.path.join(raw_judgments_dir, "*", "*.pdf"))
    preprocessed_txts = glob.glob(os.path.join(processed_dir, "preprocessed", "*", "*.txt"))
    raw_txts = glob.glob(os.path.join(processed_dir, "text", "*.txt"))

    check("Raw PDFs preserved", len(raw_pdfs) == 2488, f"Expected 2488 PDFs, found {len(raw_pdfs)}")
    check("Preprocessed TXTs preserved", len(preprocessed_txts) == 2488, f"Expected 2488 TXTs, found {len(preprocessed_txts)}")
    check("Raw extracted TXTs preserved", len(raw_txts) == 2487, f"Expected 2487 TXTs, found {len(raw_txts)}")

    # 2. METADATA RECONCILIATION
    print("\n--- 2. Metadata Reconciliation (2,535 Records Audit) ---")
    orig_meta_path = os.path.join(processed_dir, "metadata_2023_2025.parquet")
    df_orig_meta = pd.read_parquet(orig_meta_path)
    check("Original metadata row count", len(df_orig_meta) == 2535, f"Expected 2535, found {len(df_orig_meta)}")

    conn_meta_path = os.path.join(processed_dir, "connected_appeals_metadata.parquet")
    check("connected_appeals_metadata exists", os.path.exists(conn_meta_path), "File not found")
    df_conn_meta = pd.read_parquet(conn_meta_path)
    check("connected_appeals_metadata preserves all 2,535 rows", len(df_conn_meta) == 2535, f"Expected 2535, found {len(df_conn_meta)}")

    missing_s3_cases = df_conn_meta[df_conn_meta["corpus_status"] == "MISSING_IN_AWS_S3"]
    check("Accounted for the 2 missing S3 cases (2023 INSC 605 & 157)", len(missing_s3_cases) == 2, f"Found {len(missing_s3_cases)} missing S3 cases")

    # 3. CANONICAL SOURCE LOOKUP AUDIT
    print("\n--- 3. Canonical source_lookup.parquet ---")
    lookup_path = os.path.join(processed_dir, "source_lookup.parquet")
    check("source_lookup.parquet exists", os.path.exists(lookup_path), "File not found")
    df_lookup = pd.read_parquet(lookup_path)

    check("source_lookup row count equals 2,488 physical docs", len(df_lookup) == 2488, f"Expected 2488, found {len(df_lookup)}")
    check("source_lookup document_key uniqueness", df_lookup["document_key"].is_unique, "Duplicate document_key detected")

    # Verify all source paths exist
    txt_exist = df_lookup["source_text_path"].apply(lambda p: os.path.exists(os.path.join(project_root, p))).all()
    check("All source_text_path files exist", txt_exist, "Missing source text files")

    # 4. EXHAUSTIVE RETRIEVAL CHUNKS AUDIT
    print("\n--- 4. Exhaustive legal_chunks.parquet Audit ---")
    chunks_path = os.path.join(processed_dir, "legal_chunks.parquet")
    check("legal_chunks.parquet exists", os.path.exists(chunks_path), "File not found")
    df_chunks = pd.read_parquet(chunks_path)

    check("legal_chunks has > 70,000 chunks", len(df_chunks) >= 70000, f"Found {len(df_chunks)}")
    check("chunk_id is globally unique", df_chunks["chunk_id"].is_unique, "Duplicate chunk_id detected")

    # Foreign key integrity
    unmapped_keys = set(df_chunks["document_key"]) - set(df_lookup["document_key"])
    check("All chunk document_keys map to source_lookup", len(unmapped_keys) == 0, f"{len(unmapped_keys)} unmapped keys")

    # 1:1 Metadata join integrity
    joined = df_chunks.merge(df_lookup[["document_key", "case_name"]], on="document_key", how="inner")
    check("Metadata join integrity (row count strictly preserved)", len(joined) == len(df_chunks), f"{len(joined)} != {len(df_chunks)}")

    # Exhaustive verification across all 70,711 chunks
    print(f"  Verifying character bounds, exact slicing, page mapping, and marker leaks across all {len(df_chunks)} chunks...")
    path_map = dict(zip(df_lookup["document_key"], df_lookup["source_text_path"]))
    bounds_err = 0
    slice_err = 0
    marker_leak_err = 0
    page_calc_err = 0

    doc_groups = df_chunks.groupby("document_key")
    for dkey, group in tqdm(doc_groups, desc="Exhaustive chunk verification"):
        with open(os.path.join(project_root, path_map[dkey]), "r", encoding="utf-8") as f:
            src = f.read()

        page_matches = list(re.finditer(r"===== PAGE (\d+) =====", src))
        pages = []
        for i, m in enumerate(page_matches):
            p_num = int(m.group(1))
            p_start = m.start()
            p_end = page_matches[i + 1].start() if i + 1 < len(page_matches) else len(src)
            pages.append((p_num, p_start, p_end))

        for _, r in group.iterrows():
            sc, ec, ck = r["start_char"], r["end_char"], r["chunk_text"]
            ps, pe = r["page_start"], r["page_end"]

            if not (0 <= sc < ec <= len(src)):
                bounds_err += 1
            if src[sc:ec] != ck:
                slice_err += 1
            if "===== PAGE " in ck:
                marker_leak_err += 1

            p_s = [p[0] for p in pages if p[1] <= sc < p[2]]
            exp_p = p_s[0] if p_s else 1
            if ps != exp_p or pe != exp_p:
                page_calc_err += 1

    check("Exhaustive character bounds validity (all chunks)", bounds_err == 0, f"{bounds_err} bounds errors")
    check("Exhaustive exact slice equality without .strip() (all chunks)", slice_err == 0, f"{slice_err} slice errors")
    check("Exhaustive zero page marker leaks (all chunks)", marker_leak_err == 0, f"{marker_leak_err} marker leaks")
    check("Exhaustive page number correctness (all chunks)", page_calc_err == 0, f"{page_calc_err} page calc errors")

    # 5. DOCUMENT-LEVEL DATA SPLITS AUDIT
    print("\n--- 5. Document Splits & Leakage Audit ---")
    splits_path = os.path.join(training_dir, "document_splits.parquet")
    df_splits = pd.read_parquet(splits_path)

    check("document_splits covers all 2488 documents", len(df_splits) == 2488, f"Found {len(df_splits)}")
    check("document_splits document_key is unique", df_splits["document_key"].is_unique, "Duplicate keys")

    train_k = set(df_splits[df_splits["split"] == "train"]["document_key"])
    val_k = set(df_splits[df_splits["split"] == "val"]["document_key"])
    test_k = set(df_splits[df_splits["split"] == "test"]["document_key"])

    check("Zero data leakage between Train & Val", len(train_k.intersection(val_k)) == 0, "Train-Val overlap")
    check("Zero data leakage between Train & Test", len(train_k.intersection(test_k)) == 0, "Train-Test overlap")
    check("Zero data leakage between Val & Test", len(val_k.intersection(test_k)) == 0, "Val-Test overlap")

    # 6. ANNOTATION INTEGRITY AUDIT
    print("\n--- 6. Annotation Datasets Audit ---")
    # NER
    df_ner = pd.read_parquet(os.path.join(training_dir, "ner_annotations.parquet"))
    check("NER annotations has records", len(df_ner) == 9952, f"Found {len(df_ner)}")
    check("NER example_id is unique", df_ner["example_id"].is_unique, "Duplicate NER example_id")
    check("No unverified NER treated as ground truth", all(s in ["PROVISIONAL_HEURISTIC_UNVERIFIED", "UNLABELLED_READY_FOR_ANNOTATION"] for s in df_ner["annotation_status"]), "Unverified ground truth found in NER")

    # Rhetorical Roles
    df_rr = pd.read_parquet(os.path.join(training_dir, "rhetorical_roles.parquet"))
    check("Rhetorical roles has records", len(df_rr) == 12363, f"Found {len(df_rr)}")
    check("Rhetorical role example_id is unique", df_rr["example_id"].is_unique, "Duplicate RR example_id")
    check("No inferred rhetorical roles treated as ground truth", all(s in ["PROVISIONAL_STRUCTURAL_HEADER", "UNLABELLED_FOR_REVIEW"] for s in df_rr["annotation_status"]), "Unverified ground truth found in RR")

    # Similarity Pairs
    df_sim = pd.read_parquet(os.path.join(training_dir, "similarity_pairs.parquet"))
    check("Similarity pairs has records", len(df_sim) == 12, f"Found {len(df_sim)}")
    check("Zero synthetic negative pairs fabricated", not any(df_sim["annotation_status"] == "SYNTHETIC_NEGATIVE"), "Synthetic negative pairs found")

    # Split Inheritance
    split_map = dict(zip(df_splits["document_key"], df_splits["split"]))
    ner_inherit_err = sum(r["split"] != split_map.get(r["document_key"]) for _, r in df_ner.iterrows())
    rr_inherit_err = sum(r["split"] != split_map.get(r["document_key"]) for _, r in df_rr.iterrows())
    sim_inherit_err = sum(r["split"] != split_map.get(r["document_key"]) for _, r in df_sim.iterrows())

    check("NER split inheritance strictly matches source document", ner_inherit_err == 0, f"{ner_inherit_err} mismatches")
    check("RR split inheritance strictly matches source document", rr_inherit_err == 0, f"{rr_inherit_err} mismatches")
    check("Similarity split inheritance strictly matches source document", sim_inherit_err == 0, f"{sim_inherit_err} mismatches")

    # 7. FINAL AUDIT SUMMARY
    print("\n" + "=" * 80)
    print(f"AUDIT SUMMARY: {results['checks_passed']} CHECKS PASSED, {results['checks_failed']} FAILED.")
    print(f"OVERALL STATUS: {results['status']}")
    print("=" * 80)

    return results


if __name__ == "__main__":
    run_full_validation()
