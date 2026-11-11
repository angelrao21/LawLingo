"""
LawLingo Rhetorical Role Classification Annotation Workflow Generator.

Loads rhetorical_roles.parquet, document_splits.parquet, and source_lookup.parquet,
validates split consistency, builds the human-review schema with 7 canonical classes,
samples a 600-paragraph stratified gold-standard double-annotation test package across
all calendar years and paragraph positions to prevent class imbalance, and exports
annotation-ready datasets to data/annotation/rhetorical_roles/.
"""

import os
import json
import random
from typing import List, Dict, Any
import pyarrow as pa
import pyarrow.parquet as pq

# Canonical 7 Rhetorical Role Classes (mutually exclusive primary labels)
VALID_RHETORICAL_CLASSES = [
    "FACTS",
    "ISSUES",
    "ARGUMENTS",
    "EVIDENCE",
    "REASONING",
    "DECISION",
    "PROCEDURAL",
]

def load_input_datasets():
    print("Loading input datasets...")
    rr_tab = pq.read_table("data/training/rhetorical_roles.parquet")
    splits_tab = pq.read_table("data/training/document_splits.parquet")
    source_tab = pq.read_table("data/processed/source_lookup.parquet")

    rr_rows = rr_tab.to_pylist()
    splits_rows = splits_tab.to_pylist()
    source_rows = source_tab.to_pylist()

    print(f"Loaded: rr={len(rr_rows)}, splits={len(splits_rows)}, source={len(source_rows)}")
    return rr_rows, splits_rows, source_rows


def validate_and_build_review_records(
    rr_rows: List[Dict[str, Any]],
    split_map: Dict[str, str],
    year_map: Dict[str, int]
):
    review_records = []

    for r in rr_rows:
        example_id = r["example_id"]
        doc_key = r["document_key"]
        text = r["text"]
        orig_label = r["label"]
        status = r["annotation_status"]
        split = r["split"]

        # Validate split consistency
        expected_split = split_map.get(doc_key)
        assert expected_split == split, f"Split mismatch for {doc_key}: row has {split}, expected {expected_split}"

        # Heuristic suggestion logic:
        # Only treat existing DECISION / FACTS as non-binding suggestions if flagged as PROVISIONAL_STRUCTURAL_HEADER.
        # NEVER treat UNKNOWN as a genuine suggestion or class!
        is_heuristic = (status == "PROVISIONAL_STRUCTURAL_HEADER" and orig_label in ["DECISION", "FACTS"])
        suggested_label = orig_label if is_heuristic else ""

        # Extract paragraph position (e.g. from rr_2023_INSC_1004_p0002 -> 2)
        try:
            p_pos = int(example_id.split("_p")[-1])
        except Exception:
            p_pos = -1

        review_records.append({
            # Original preserved fields
            "example_id": example_id,
            "document_key": doc_key,
            "text": text,
            "existing_label": orig_label,
            "annotation_status": status,
            "split": split,
            "judgment_year": year_map.get(doc_key, -1),
            "paragraph_position": p_pos,
            # Suggestion & Review fields (Never treated as ground truth)
            "suggested_label": suggested_label,
            "is_heuristic_suggestion": is_heuristic,
            "verified_primary_label": "",
            "secondary_labels": "[]",
            "annotator_id": "",
            "review_status": "PENDING_REVIEW",
            "annotation_notes": "",
            "review_timestamp": "",
        })

    return review_records


def sample_gold_standard_double_annotation_set(
    test_records: List[Dict[str, Any]],
    total_samples: int = 600,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Samples a balanced 600-paragraph gold-standard test set for double annotation:
    - 200 paragraphs from 2023
    - 200 paragraphs from 2024
    - 200 paragraphs from 2025
    - Stratified across paragraph positions (p0-p4) to avoid structural position and class bias.
    - Includes all test provisional suggestions for audit.
    """
    rng = random.Random(seed)

    by_year_pos = {}
    for r in test_records:
        yr = r["judgment_year"]
        pos = r["paragraph_position"]
        key = (yr, pos)
        if key not in by_year_pos:
            by_year_pos[key] = []
        by_year_pos[key].append(r)

    # For each year (2023, 2024, 2025) and positions (0, 1, 2, 3, 4):
    # 200 per year / 5 positions = 40 paragraphs per (year, position) cell!
    samples_per_cell = 40
    selected = []

    for yr in [2023, 2024, 2025]:
        year_selected = []
        for pos in [0, 1, 2, 3, 4]:
            pool_cell = by_year_pos.get((yr, pos), [])
            # Priority: Include any provisional suggestions in this cell first
            prov_in_cell = [r for r in pool_cell if r["is_heuristic_suggestion"]]
            unlabel_in_cell = [r for r in pool_cell if not r["is_heuristic_suggestion"]]

            cell_picked = list(prov_in_cell)
            needed = samples_per_cell - len(cell_picked)
            if needed > 0 and len(unlabel_in_cell) >= needed:
                cell_picked.extend(rng.sample(unlabel_in_cell, needed))
            elif needed > 0:
                cell_picked.extend(unlabel_in_cell)

            year_selected.extend(cell_picked)

        # In case a cell was slightly short, top up from the year's remaining items
        if len(year_selected) < 200:
            remaining = [r for r in test_records if r["judgment_year"] == yr and r not in year_selected]
            shortage = 200 - len(year_selected)
            year_selected.extend(rng.sample(remaining, shortage))
        elif len(year_selected) > 200:
            year_selected = year_selected[:200]

        selected.extend(year_selected)

    assert len(selected) == total_samples, f"Expected {total_samples}, got {len(selected)}"
    rng.shuffle(selected)

    # Assign gold sample IDs and double-annotation tracking fields
    gold_records = []
    for idx, r in enumerate(selected, start=1):
        rec = dict(r)
        rec["gold_sample_id"] = f"rr_gold_{idx:04d}"
        rec["sampling_stratum"] = f"YEAR_{rec['judgment_year']}_POS_{rec['paragraph_position']}"
        rec["annotator_1_primary_label"] = ""
        rec["annotator_1_secondary_labels"] = "[]"
        rec["annotator_1_id"] = ""
        rec["annotator_1_status"] = "PENDING"
        rec["annotator_1_notes"] = ""
        rec["annotator_2_primary_label"] = ""
        rec["annotator_2_secondary_labels"] = "[]"
        rec["annotator_2_id"] = ""
        rec["annotator_2_status"] = "PENDING"
        rec["annotator_2_notes"] = ""
        rec["adjudicated_primary_label"] = ""
        rec["adjudicated_secondary_labels"] = "[]"
        rec["adjudicator_id"] = ""
        rec["adjudication_status"] = "PENDING"
        rec["adjudication_notes"] = ""
        rec["is_disagreement"] = False
        rec["disagreement_type"] = ""
        rec["iaa_cohen_kappa"] = -1.0
        gold_records.append(rec)

    print(f"Sampled {len(gold_records)} gold-standard test paragraphs:")
    for yr in [2023, 2024, 2025]:
        cnt = sum(1 for g in gold_records if g["judgment_year"] == yr)
        print(f"  Year {yr}: {cnt} paragraphs")

    return gold_records


def save_parquet(records: List[Dict[str, Any]], path: str):
    print(f"Saving Parquet table to {path} ({len(records)} rows)...")
    table = pa.Table.from_pylist(records)
    pq.write_table(table, path, compression="snappy")
    print(f"Saved {path} successfully ({os.path.getsize(path)/1024:.1f} KB)")


def save_jsonl(records: List[Dict[str, Any]], path: str):
    print(f"Saving JSONL to {path} ({len(records)} rows)...")
    with open(path, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Saved {path} successfully ({os.path.getsize(path)/1024:.1f} KB)")


def main():
    os.makedirs("data/annotation/rhetorical_roles", exist_ok=True)
    rr_rows, splits_rows, source_rows = load_input_datasets()

    split_map = {r["document_key"]: r["split"] for r in splits_rows}
    year_map = {r["document_key"]: r["year"] for r in splits_rows}

    # Validate split coverage
    assert len(split_map) == 2488
    assert len(year_map) == 2488

    review_pool = validate_and_build_review_records(rr_rows, split_map, year_map)

    # Split pools
    train_pool = [r for r in review_pool if r["split"] == "train"]
    val_pool = [r for r in review_pool if r["split"] == "val"]
    test_pool = [r for r in review_pool if r["split"] == "test"]

    print(f"Pool breakdown: train={len(train_pool)}, val={len(val_pool)}, test={len(test_pool)}")

    # Gold standard double-annotation test set (600 paragraphs)
    gold_test = sample_gold_standard_double_annotation_set(test_pool, total_samples=600, seed=42)

    # Save exports
    save_parquet(review_pool, "data/annotation/rhetorical_roles/rhetorical_roles_annotation_pool.parquet")
    save_parquet(train_pool, "data/annotation/rhetorical_roles/rr_train_tasks.parquet")
    save_parquet(val_pool, "data/annotation/rhetorical_roles/rr_val_tasks.parquet")
    save_parquet(test_pool, "data/annotation/rhetorical_roles/rr_test_tasks.parquet")
    save_parquet(gold_test, "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet")
    save_jsonl(gold_test, "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.jsonl")

    # Sample preview for human inspection
    preview_samples = []
    # 2 provisional headers, 3 unlabelled across positions, 2 gold test
    for r in review_pool:
        if r["is_heuristic_suggestion"] and len(preview_samples) < 2:
            preview_samples.append(r)
    for pos in [0, 2, 4]:
        for r in train_pool:
            if not r["is_heuristic_suggestion"] and r["paragraph_position"] == pos:
                preview_samples.append(r)
                break
    for r in gold_test[:2]:
        preview_samples.append(r)

    with open("data/annotation/rhetorical_roles/rr_annotation_sample_preview.json", "w", encoding="utf-8") as f:
        json.dump(preview_samples, f, indent=2, ensure_ascii=False)
    print("Saved data/annotation/rhetorical_roles/rr_annotation_sample_preview.json")

    # Manifest for gold test package
    manifest = {
        "dataset_name": "LawLingo Rhetorical Role Classification Gold Standard Double-Annotation Test Set",
        "version": "1.0.0",
        "total_records": len(gold_test),
        "split": "test",
        "source_split_size": len(test_pool),
        "sampling_strategy": "Stratified random sample (seed=42): 200 per year (2023, 2024, 2025) across positions 0-4",
        "classification_paradigm": "Mutually Exclusive Single-Label Classification (verified_primary_label) with optional secondary_labels",
        "canonical_classes": VALID_RHETORICAL_CLASSES,
        "double_annotation_protocol": {
            "annotators_per_example": 2,
            "adjudication_required": "When annotator_1_primary_label != annotator_2_primary_label",
            "agreement_metrics": ["Cohen's Kappa (nominal)", "Accuracy / Exact Match", "Per-Class F1"],
            "target_agreement": ">= 0.80 Cohen's Kappa"
        },
        "files": {
            "parquet": "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet",
            "jsonl": "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.jsonl"
        }
    }
    with open("data/annotation/rhetorical_roles/rr_gold_test_double_annotation_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("Saved data/annotation/rhetorical_roles/rr_gold_test_double_annotation_manifest.json")

    print("Rhetorical roles annotation preparation completed successfully!")

if __name__ == "__main__":
    main()

