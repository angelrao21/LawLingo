"""
build_retrieval_storage.py - Builder for Storage Location B (Retrieval & Corpus Store).

Generates:
1. data/processed/source_lookup.parquet: Canonical 1-to-1 metadata lookup per physical document (2,488 rows).
2. data/processed/connected_appeals_metadata.parquet: Complete mapping preserving all 2,535 metadata records.
3. data/processed/legal_chunks.parquet: Page-bounded, paragraph- and sentence-respecting retrieval chunks
   guaranteeing zero page marker leaks and exact slice equality source_text[start_char:end_char] == chunk_text.
"""

import os
import re
import glob
import argparse
import pandas as pd
from tqdm import tqdm


def get_document_key(year, stem):
    """Generate a deterministic, unique document_key."""
    if stem.startswith(f"{year}_INSC_"):
        return stem
    return f"{year}_{stem}"


def chunk_judgment_text(text, doc_key, target_min=600, target_max=1800):
    """
    Chunk preprocessed judgment text strictly within page boundaries.
    Guarantees:
    - No '===== PAGE X =====' markers inside chunk_text
    - Exact equality: text[start_char:end_char] == chunk_text (without strip)
    - Valid page_start and page_end mapped directly to the containing page
    """
    # 1. Map all page boundaries
    page_matches = list(re.finditer(r"===== PAGE (\d+) =====", text))
    pages = []
    if page_matches:
        for i, m in enumerate(page_matches):
            p_num = int(m.group(1))
            p_start = m.start()
            p_end = page_matches[i + 1].start() if i + 1 < len(page_matches) else len(text)
            pages.append((p_num, p_start, p_end))
    else:
        # Fallback if no page markers exist
        pages = [(1, 0, len(text))]

    chunks = []
    c_idx = 0

    for p_num, p_start, p_end in pages:
        page_block = text[p_start:p_end]
        # Skip leading page marker header
        m = re.match(r"^===== PAGE \d+ =====\n*", page_block)
        marker_len = m.end() if m else 0
        content_start = p_start + marker_len
        content_end = p_end
        content = text[content_start:content_end]

        if not content.strip():
            continue

        # Extract paragraphs within this page
        para_spans = []
        for pm in re.finditer(r"(?:^|\n\n+)(.+?)(?=\n\n+|$)", content, re.DOTALL):
            p_text = pm.group(1).strip()
            if not p_text or re.match(r"^===== PAGE \d+ =====$", p_text):
                continue
            # Store exact start and end in document text
            para_spans.append((content_start + pm.start(1), content_start + pm.end(1), p_text))

        curr_start = None
        curr_end = None
        curr_len = 0

        for ps, pe, pt in para_spans:
            # If paragraph itself is excessively large, split by sentences
            if len(pt) > 2400:
                if curr_start is not None:
                    ck_text = text[curr_start:curr_end]
                    chunks.append({
                        "chunk_id": f"{doc_key}_c{c_idx:04d}",
                        "document_key": doc_key,
                        "chunk_text": ck_text,
                        "chunk_index": c_idx,
                        "start_char": curr_start,
                        "end_char": curr_end,
                        "page_start": p_num,
                        "page_end": p_num,
                    })
                    c_idx += 1
                    curr_start = None
                    curr_end = None
                    curr_len = 0

                # Sentence-level chunking within this paragraph
                sent_spans = []
                for sm in re.finditer(r"(?:^|\s*)(.+?[.!?])(?=\s+[A-Z0-9(\[\"\'\u201c]|$)", pt, re.DOTALL):
                    s_str = sm.group(1).strip()
                    if s_str:
                        sent_spans.append((ps + sm.start(1), ps + sm.end(1), s_str))

                if not sent_spans:
                    sent_spans = [(ps, pe, pt)]

                s_start = None
                s_end = None
                s_len = 0
                for ss, se, st in sent_spans:
                    if s_start is None:
                        s_start = ss
                    if s_len + len(st) > target_max and s_len >= target_min:
                        ck_text = text[s_start:s_end]
                        chunks.append({
                            "chunk_id": f"{doc_key}_c{c_idx:04d}",
                            "document_key": doc_key,
                            "chunk_text": ck_text,
                            "chunk_index": c_idx,
                            "start_char": s_start,
                            "end_char": s_end,
                            "page_start": p_num,
                            "page_end": p_num,
                        })
                        c_idx += 1
                        s_start = ss
                        s_end = se
                        s_len = len(st)
                    else:
                        s_end = se
                        s_len += len(st)

                if s_start is not None:
                    ck_text = text[s_start:s_end]
                    chunks.append({
                        "chunk_id": f"{doc_key}_c{c_idx:04d}",
                        "document_key": doc_key,
                        "chunk_text": ck_text,
                        "chunk_index": c_idx,
                        "start_char": s_start,
                        "end_char": s_end,
                        "page_start": p_num,
                        "page_end": p_num,
                    })
                    c_idx += 1
                continue

            if curr_start is None:
                curr_start = ps

            if curr_len + len(pt) > target_max and curr_len >= target_min:
                ck_text = text[curr_start:curr_end]
                chunks.append({
                    "chunk_id": f"{doc_key}_c{c_idx:04d}",
                    "document_key": doc_key,
                    "chunk_text": ck_text,
                    "chunk_index": c_idx,
                    "start_char": curr_start,
                    "end_char": curr_end,
                    "page_start": p_num,
                    "page_end": p_num,
                })
                c_idx += 1
                curr_start = ps
                curr_end = pe
                curr_len = len(pt)
            else:
                curr_end = pe
                curr_len += len(pt)

        if curr_start is not None:
            ck_text = text[curr_start:curr_end]
            chunks.append({
                "chunk_id": f"{doc_key}_c{c_idx:04d}",
                "document_key": doc_key,
                "chunk_text": ck_text,
                "chunk_index": c_idx,
                "start_char": curr_start,
                "end_char": curr_end,
                "page_start": p_num,
                "page_end": p_num,
            })
            c_idx += 1

    return chunks


def build_retrieval_storage(sample_size=None):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    processed_dir = os.path.join(project_root, "data", "processed")
    preprocessed_dir = os.path.join(processed_dir, "preprocessed")
    raw_judgments_dir = os.path.join(project_root, "data", "raw", "judgments")
    meta_parquet_path = os.path.join(processed_dir, "metadata_2023_2025.parquet")

    print("Loading source metadata...")
    df_meta = pd.read_parquet(meta_parquet_path)
    df_meta["safe_case_id"] = df_meta["case_id"].str.strip().str.replace(" ", "_").str.replace("/", "_")
    df_meta.loc[df_meta["safe_case_id"] == "", "safe_case_id"] = "unknown_case"

    # 1. Discover all physical preprocessed documents
    doc_files = []
    doc_file_map = {}  # (year, safe_case_id) -> doc_info
    for yr in [2023, 2024, 2025]:
        yr_dir = os.path.join(preprocessed_dir, str(yr))
        txts = sorted(glob.glob(os.path.join(yr_dir, "*_FINAL_PREPROCESSED.txt")))
        for t in txts:
            stem = os.path.basename(t).replace("_FINAL_PREPROCESSED.txt", "")
            doc_key = get_document_key(yr, stem)
            dinfo = {
                "year": yr,
                "stem": stem,
                "document_key": doc_key,
                "text_path": t,
                "pdf_path": os.path.join(raw_judgments_dir, str(yr), f"{stem}.pdf"),
            }
            doc_files.append(dinfo)
            doc_file_map[(yr, stem)] = dinfo

    print(f"Discovered {len(doc_files)} total preprocessed documents across 2023–2025.")

    if sample_size:
        print(f"Limiting to sample of {sample_size} documents.")
        doc_files = doc_files[:sample_size]

    # 2. Build Canonical Metadata Lookup (One row per physical document = 2,488 rows)
    lookup_rows = []
    for d in doc_files:
        yr = d["year"]
        stem = d["stem"]
        dkey = d["document_key"]

        matches = df_meta[(df_meta["year"] == yr) & (df_meta["safe_case_id"] == stem)]
        if matches.empty:
            matches = df_meta[(df_meta["year"] == yr) & (df_meta["path"] == stem)]

        if not matches.empty:
            primary_rec = matches.iloc[0]
            connected_cnt = len(matches)
        else:
            primary_rec = {
                "case_id": stem.replace("_", " "),
                "title": f"Supreme Court Judgment ({stem})",
                "citation": "",
                "petitioner": "",
                "respondent": "",
                "decision_date": "",
                "disposal_nature": "",
                "judge": "",
            }
            connected_cnt = 0

        rel_text_path = os.path.relpath(d["text_path"], project_root)
        rel_pdf_path = os.path.relpath(d["pdf_path"], project_root) if os.path.exists(d["pdf_path"]) else ""

        lookup_rows.append({
            "document_key": dkey,
            "case_id": primary_rec["case_id"],
            "case_name": primary_rec["title"],
            "citation": primary_rec["citation"],
            "petitioner": primary_rec["petitioner"],
            "respondent": primary_rec["respondent"],
            "judgment_year": yr,
            "decision_date": primary_rec["decision_date"],
            "judge": primary_rec["judge"],
            "disposal_nature": primary_rec["disposal_nature"],
            "court": "Supreme Court of India",
            "source_pdf_path": rel_pdf_path,
            "source_text_path": rel_text_path,
            "connected_records_count": connected_cnt,
        })

    df_lookup = pd.DataFrame(lookup_rows)

    # 3. Build Complete Connected Appeals Metadata (Exact 2,535 rows from metadata_2023_2025)
    connected_records = []
    for _, r in df_meta.iterrows():
        yr = r["year"]
        scid = r["safe_case_id"]
        
        # Check if corresponding physical document exists
        if (yr, scid) in doc_file_map:
            dinfo = doc_file_map[(yr, scid)]
            dkey = dinfo["document_key"]
            status = "AVAILABLE"
        else:
            dkey = scid if scid != "unknown_case" else f"{yr}_{scid}"
            status = "MISSING_IN_AWS_S3"

        connected_records.append({
            "document_key": dkey,
            "case_id": r["case_id"],
            "case_name": r["title"],
            "citation": r["citation"],
            "petitioner": r["petitioner"],
            "respondent": r["respondent"],
            "judgment_year": yr,
            "decision_date": r["decision_date"],
            "disposal_nature": r["disposal_nature"],
            "judge": r["judge"],
            "cnr": r["cnr"],
            "path": r["path"],
            "corpus_status": status,
        })

    df_connected = pd.DataFrame(connected_records)

    out_lookup_path = os.path.join(processed_dir, "source_lookup.parquet")
    out_connected_path = os.path.join(processed_dir, "connected_appeals_metadata.parquet")

    if not sample_size:
        df_lookup.to_parquet(out_lookup_path, index=False)
        df_connected.to_parquet(out_connected_path, index=False)
        print(f"Saved {len(df_lookup)} canonical records -> {out_lookup_path}")
        print(f"Saved {len(df_connected)} connected records (all 2,535 preserved) -> {out_connected_path}")

    # 4. Build Legal Retrieval Chunks with Page Boundary Isolation
    print("Generating retrieval chunks...")
    all_chunks = []
    exact_match_errors = 0
    marker_leak_errors = 0

    for d in tqdm(doc_files, desc="Chunking legal judgments"):
        with open(d["text_path"], "r", encoding="utf-8") as f:
            text = f.read()

        chunks = chunk_judgment_text(text, d["document_key"])
        for c in chunks:
            # Exact slice check without strip
            slice_text = text[c["start_char"]:c["end_char"]]
            if slice_text != c["chunk_text"]:
                exact_match_errors += 1
            if "===== PAGE " in c["chunk_text"]:
                marker_leak_errors += 1
            all_chunks.append(c)

    df_chunks = pd.DataFrame(all_chunks)
    out_chunks_path = os.path.join(processed_dir, "legal_chunks.parquet")

    if not sample_size:
        df_chunks.to_parquet(out_chunks_path, index=False)
        print(f"Saved {len(df_chunks)} retrieval chunks -> {out_chunks_path}")
    else:
        print(f"Sample generated {len(df_chunks)} chunks from {len(doc_files)} files.")

    print(f"Chunk exact slice equality errors: {exact_match_errors}")
    print(f"Chunk page marker leak errors: {marker_leak_errors}")
    return df_lookup, df_chunks, df_connected


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Storage Location B (Retrieval & Corpus)")
    parser.add_argument("--sample", type=int, default=None, help="Process sample of N documents")
    args = parser.parse_args()

    build_retrieval_storage(sample_size=args.sample)
