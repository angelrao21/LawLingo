"""
build_training_storage.py - Builder for Storage Location A (Model Training Store).

Generates compact, task-specific, un-duplicated training datasets in data/training/:
1. document_splits.parquet: Document-level (judgment-level) Train/Val/Test split mapping (seed=42).
2. ner_annotations.parquet: Annotation-ready Legal NER dataset (PROVISIONAL_HEURISTIC or UNLABELLED).
3. rhetorical_roles.parquet: Rhetorical role classification dataset with explicit court-header-grounded
   labels marked PROVISIONAL_STRUCTURAL_HEADER and general text marked UNKNOWN/UNLABELLED_FOR_REVIEW.
4. similarity_pairs.parquet: Strict schema-defined similarity dataset preserving genuine connected
   matters with PROVISIONAL_CONNECTED_MATTER status, avoiding fabricated fake negatives.
5. README_TRAINING_SCHEMAS.md: Annotation guidelines, label schemas, and verification instructions.
"""

import os
import re
import json
import glob
import argparse
import numpy as np
import pandas as pd
from tqdm import tqdm


def get_document_key(year, stem):
    if stem.startswith(f"{year}_INSC_"):
        return stem
    return f"{year}_{stem}"


def build_document_splits(doc_files, seed=42):
    """
    Create a strictly document-level split across all judgments:
    70% Train, 15% Validation, 15% Test.
    """
    np.random.seed(seed)
    doc_keys = [d["document_key"] for d in doc_files]
    years = [d["year"] for d in doc_files]

    df = pd.DataFrame({"document_key": doc_keys, "year": years})
    # Stratified split by year to maintain temporal distribution
    splits = []
    for yr, group in df.groupby("year"):
        shuffled = group.sample(frac=1.0, random_state=seed).reset_index(drop=True)
        n = len(shuffled)
        n_train = int(n * 0.70)
        n_val = int(n * 0.15)
        
        assigned = ["train"] * n_train + ["val"] * n_val + ["test"] * (n - n_train - n_val)
        shuffled["split"] = assigned
        splits.append(shuffled)

    df_splits = pd.concat(splits, ignore_index=True)
    return df_splits


def extract_ner_candidates(text, doc_key, split, max_sentences_per_doc=4):
    """
    Extract representative legal sentences with exact character spans for NER.
    Preserves exact character alignment.
    Marks heuristic annotations as PROVISIONAL_HEURISTIC_UNVERIFIED.
    """
    # Clean text of page markers for sentence analysis
    clean_text = re.sub(r"===== PAGE \d+ =====\n*", "", text)
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(\[\"\'\u201c])", clean_text)
    
    # Patterns for legal entity detection
    act_pattern = re.compile(r"\b([A-Z][a-zA-Z\s]{3,40}(?:Act|Code|Rules|Order|Regulations|Constitution)),?\s*(\d{4})\b")
    sec_pattern = re.compile(r"\b(Section|Article|Order|Rule)\s+([0-9A-Za-z]+(?:\([0-9A-Za-z]+\))*)", re.IGNORECASE)
    citation_pattern = re.compile(r"(\[\d{4}\]\s*\d+\s*S\.C\.R\.\s*\d+|\b\d{4}\s*INSC\s*\d+\b|\b\d{4}\s*\(\d+\)\s*SCC\s*\d+\b)")
    court_pattern = re.compile(r"\b(Supreme Court(?: of India)?|High Court(?: of [A-Za-z\s]+)?|Trial Court|Sessions Court)\b")
    date_pattern = re.compile(r"\b(\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|\d{2}-\d{2}-\d{4})\b")

    ner_examples = []
    s_idx = 0

    for sent in sentences:
        sent_str = sent.strip()
        if len(sent_str) < 40 or len(sent_str) > 500:
            continue

        spans = []
        # Find matches
        for m in act_pattern.finditer(sent_str):
            spans.append({"start": m.start(), "end": m.end(), "label": "STATUTE", "text": m.group(0)})
        for m in sec_pattern.finditer(sent_str):
            spans.append({"start": m.start(), "end": m.end(), "label": "SECTION", "text": m.group(0)})
        for m in citation_pattern.finditer(sent_str):
            spans.append({"start": m.start(), "end": m.end(), "label": "CASE_CITATION", "text": m.group(0)})
        for m in court_pattern.finditer(sent_str):
            spans.append({"start": m.start(), "end": m.end(), "label": "COURT", "text": m.group(0)})
        for m in date_pattern.finditer(sent_str):
            spans.append({"start": m.start(), "end": m.end(), "label": "DATE", "text": m.group(0)})

        # Remove overlapping spans
        spans = sorted(spans, key=lambda x: x["start"])
        clean_spans = []
        last_end = -1
        for sp in spans:
            if sp["start"] >= last_end:
                clean_spans.append(sp)
                last_end = sp["end"]

        # Validate that spans exactly match substring
        valid_spans = [sp for sp in clean_spans if sent_str[sp["start"]:sp["end"]] == sp["text"]]

        status = "PROVISIONAL_HEURISTIC_UNVERIFIED" if valid_spans else "UNLABELLED_READY_FOR_ANNOTATION"

        ner_examples.append({
            "example_id": f"ner_{doc_key}_s{s_idx:04d}",
            "document_key": doc_key,
            "text": sent_str,
            "entity_spans": json.dumps(valid_spans),
            "entity_count": len(valid_spans),
            "annotation_status": status,
            "split": split,
        })
        s_idx += 1
        if s_idx >= max_sentences_per_doc:
            break

    return ner_examples


def extract_rhetorical_candidates(text, doc_key, split, max_paras=6):
    """
    Extract paragraphs with rhetorical role labels.
    Only assigns ISSUES or DECISION when grounded in explicit court-published headers.
    All other paragraphs marked as UNKNOWN with UNLABELLED_FOR_REVIEW status.
    """
    clean_text = re.sub(r"===== PAGE \d+ =====\n*", "", text)
    paras = [p.strip() for p in re.split(r"\n\n+", clean_text) if len(p.strip()) > 80]

    rr_examples = []
    p_idx = 0

    for p in paras:
        # Check for explicit headnote headers
        if re.match(r"^(?:Issue for Consideration|Issue\(s\)|Points? for determination)\b", p, re.IGNORECASE):
            label = "ISSUES"
            status = "PROVISIONAL_STRUCTURAL_HEADER"
        elif re.match(r"^(?:Held:|HELD\b|Conclusion\b)", p, re.IGNORECASE):
            label = "DECISION"
            status = "PROVISIONAL_STRUCTURAL_HEADER"
        elif re.match(r"^(?:Headnotes?|HEADNOTES?)\b", p, re.IGNORECASE):
            label = "OTHER"
            status = "PROVISIONAL_STRUCTURAL_HEADER"
        elif re.match(r"^(?:Facts of the case|Brief facts|The facts relevant)\b", p, re.IGNORECASE):
            label = "FACTS"
            status = "PROVISIONAL_STRUCTURAL_HEADER"
        else:
            label = "UNKNOWN"
            status = "UNLABELLED_FOR_REVIEW"

        rr_examples.append({
            "example_id": f"rr_{doc_key}_p{p_idx:04d}",
            "document_key": doc_key,
            "text": p[:1500],  # Keep compact
            "label": label,
            "annotation_status": status,
            "split": split,
        })
        p_idx += 1
        if p_idx >= max_paras:
            break

    return rr_examples


def build_training_storage(sample_size=None):
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    training_dir = os.path.join(project_root, "data", "training")
    processed_dir = os.path.join(project_root, "data", "processed")
    preprocessed_dir = os.path.join(processed_dir, "preprocessed")
    meta_parquet_path = os.path.join(processed_dir, "metadata_2023_2025.parquet")

    os.makedirs(training_dir, exist_ok=True)

    # 1. Discover all preprocessed files
    doc_files = []
    for yr in [2023, 2024, 2025]:
        yr_dir = os.path.join(preprocessed_dir, str(yr))
        txts = sorted(glob.glob(os.path.join(yr_dir, "*_FINAL_PREPROCESSED.txt")))
        for t in txts:
            stem = os.path.basename(t).replace("_FINAL_PREPROCESSED.txt", "")
            doc_key = get_document_key(yr, stem)
            doc_files.append({
                "year": yr,
                "stem": stem,
                "document_key": doc_key,
                "text_path": t,
            })

    print(f"Discovered {len(doc_files)} documents for training storage builder.")
    if sample_size:
        print(f"Limiting to sample of {sample_size} documents.")
        doc_files = doc_files[:sample_size]

    # 2. Build Document-level Splits
    df_splits = build_document_splits(doc_files, seed=42)
    split_map = dict(zip(df_splits["document_key"], df_splits["split"]))

    out_splits_path = os.path.join(training_dir, "document_splits.parquet")
    if not sample_size:
        df_splits.to_parquet(out_splits_path, index=False)
        print(f"Saved {len(df_splits)} document splits -> {out_splits_path}")

    # 3. Build NER Dataset
    print("Building NER dataset...")
    all_ner = []
    for d in tqdm(doc_files, desc="Extracting NER candidates"):
        with open(d["text_path"], "r", encoding="utf-8") as f:
            text = f.read()
        sp = split_map.get(d["document_key"], "train")
        all_ner.extend(extract_ner_candidates(text, d["document_key"], sp, max_sentences_per_doc=4))

    df_ner = pd.DataFrame(all_ner)
    out_ner_path = os.path.join(training_dir, "ner_annotations.parquet")
    if not sample_size:
        df_ner.to_parquet(out_ner_path, index=False)
        print(f"Saved {len(df_ner)} NER candidate examples -> {out_ner_path}")

    # 4. Build Rhetorical Roles Dataset
    print("Building Rhetorical Roles dataset...")
    all_rr = []
    for d in tqdm(doc_files, desc="Extracting Rhetorical Role candidates"):
        with open(d["text_path"], "r", encoding="utf-8") as f:
            text = f.read()
        sp = split_map.get(d["document_key"], "train")
        all_rr.extend(extract_rhetorical_candidates(text, d["document_key"], sp, max_paras=5))

    df_rr = pd.DataFrame(all_rr)
    out_rr_path = os.path.join(training_dir, "rhetorical_roles.parquet")
    if not sample_size:
        df_rr.to_parquet(out_rr_path, index=False)
        print(f"Saved {len(df_rr)} Rhetorical Role candidate examples -> {out_rr_path}")

    # 5. Build Semantic Similarity Dataset (Schema + Genuine Connected Matters)
    print("Building Semantic Similarity dataset schema & connected matter records...")
    df_meta = pd.read_parquet(meta_parquet_path)
    df_meta["safe_case_id"] = df_meta["case_id"].str.strip().str.replace(" ", "_").str.replace("/", "_")
    df_meta.loc[df_meta["safe_case_id"] == "", "safe_case_id"] = "unknown_case"

    # Identify connected appeals (multiple records sharing the exact same judgment/case_id)
    dup_cases = df_meta[df_meta.duplicated(subset=["case_id", "year"], keep=False)].copy()
    
    sim_pairs = []
    pair_id = 0
    for (cid, yr), group in dup_cases.groupby(["case_id", "year"]):
        if cid == "" or pd.isna(cid):
            continue
        group_records = group.to_dict("records")
        for i in range(len(group_records)):
            for j in range(i + 1, len(group_records)):
                dkey = get_document_key(yr, group_records[i]["safe_case_id"])
                sp = split_map.get(dkey, "train")
                sim_pairs.append({
                    "pair_id": f"sim_conn_{pair_id:05d}",
                    "document_key": dkey,
                    "query_text": f"Appeal Title: {group_records[i]['title']}. Disposal: {group_records[i]['disposal_nature']}",
                    "candidate_text": f"Connected Appeal: {group_records[j]['title']}. Citation: {group_records[j]['citation']}",
                    "relevance_label": 3.0,  # Co-decided connected appeals share 100% legal context
                    "annotation_status": "PROVISIONAL_CONNECTED_MATTER",
                    "split": sp,
                })
                pair_id += 1

    df_sim = pd.DataFrame(sim_pairs)
    out_sim_path = os.path.join(training_dir, "similarity_pairs.parquet")
    if not sample_size:
        df_sim.to_parquet(out_sim_path, index=False)
        print(f"Saved {len(df_sim)} genuine connected matter similarity pairs -> {out_sim_path}")

    # 6. Write Annotation Guidelines & Schemas Documentation
    schema_readme_path = os.path.join(training_dir, "README_TRAINING_SCHEMAS.md")
    with open(schema_readme_path, "w", encoding="utf-8") as f:
        f.write("""# LawLingo: Model Training Datasets & Annotation Schemas (Storage Location A)

This directory (`data/training/`) stores compact, task-specific datasets formatted strictly for NLP model training and evaluation.

---

## 1. Document-Level Data Splits (`document_splits.parquet`)
- **Partition Ratio**: 70% Train, 15% Validation, 15% Test.
- **Stratification**: Partitioned at the **judgment level** stratified by calendar year (`seed=42`).
- **No Data Leakage**: All sentences, paragraphs, or chunks from a given case reside strictly within one split partition.

---

## 2. Legal Named Entity Recognition (`ner_annotations.parquet`)
- **Schema**:
  - `example_id`: Unique example identifier (`ner_{document_key}_s{index}`).
  - `document_key`: Foreign key mapping to `source_lookup.parquet`.
  - `text`: Sentence text.
  - `entity_spans`: JSON list of span annotations `[{"start": int, "end": int, "label": str, "text": str}]`.
  - `entity_count`: Number of extracted entities.
  - `annotation_status`: `PROVISIONAL_HEURISTIC_UNVERIFIED` or `UNLABELLED_READY_FOR_ANNOTATION`.
  - `split`: `train`, `val`, or `test`.
- **Entity Label Schema**:
  - `PERSON`: Named judges, appellants, respondents, advocates.
  - `COURT`: Supreme Court, High Courts, Tribunals, Sessions Courts.
  - `ORGANIZATION`: Government departments, corporate entities, statutory bodies.
  - `STATUTE`: Official Acts, Codes, Orders (e.g. *Code of Criminal Procedure, 1973*).
  - `SECTION`: Statutory provisions (e.g. *Section 302*, *Article 226*).
  - `CASE_CITATION`: Neutral citations or reporter citations (e.g. *[2023] 16 S.C.R. 872*).
  - `DATE`: Pronouncement and event dates.
  - `LOCATION`: Jurisdictions, districts, states.
- **Verification Notice**: Heuristic labels are marked provisional. No supervised training should be performed until annotations are verified by a human expert.

---

## 3. Rhetorical Role Classification (`rhetorical_roles.parquet`)
- **Schema**:
  - `example_id`: Unique example identifier (`rr_{document_key}_p{index}`).
  - `document_key`: Foreign key mapping to `source_lookup.parquet`.
  - `text`: Paragraph text.
  - `label`: `FACTS`, `ISSUES`, `ARGUMENTS`, `EVIDENCE`, `REASONING`, `DECISION`, `PROCEDURAL`, `OTHER`, `UNKNOWN`.
  - `annotation_status`: `PROVISIONAL_STRUCTURAL_HEADER` (grounded in explicit judgment headnotes) or `UNLABELLED_FOR_REVIEW` (general text marked `UNKNOWN`).
  - `split`: `train`, `val`, or `test`.
- **Annotation Guidelines**:
  - `ISSUES`: The legal questions framed by the court for decision.
  - `FACTS`: Chronological background events leading to the litigation.
  - `ARGUMENTS`: Contentions raised by appellant/petitioner or respondent counsel.
  - `REASONING`: Court's legal analysis, statutory interpretation, and synthesis.
  - `DECISION`: Final ruling, directions, and disposition (allowed/dismissed).

---

## 4. Semantic Similarity (`similarity_pairs.parquet`)
- **Schema**:
  - `pair_id`: Unique identifier (`sim_conn_{index}`).
  - `document_key`: Foreign key mapping to `source_lookup.parquet`.
  - `query_text`: Reference query or first appeal description.
  - `candidate_text`: Candidate appeal description or legal holding.
  - `relevance_label`: Continuous score 0.0 – 3.0.
  - `annotation_status`: `PROVISIONAL_CONNECTED_MATTER` (genuine co-decided appeals) or `SCHEMA_DEFINED_PENDING_ANNOTATION`.
  - `split`: `train`, `val`, or `test`.
- **Integrity Rule**: No fake negative or synthetic pairs have been generated. Unobserved document pairs must not be assumed to be irrelevant.
""")
        print(f"Saved training schema documentation -> {schema_readme_path}")

    return df_splits, df_ner, df_rr, df_sim


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build Storage Location A (Training Data)")
    parser.add_argument("--sample", type=int, default=None, help="Process sample of N documents")
    args = parser.parse_args()

    build_training_storage(sample_size=args.sample)
