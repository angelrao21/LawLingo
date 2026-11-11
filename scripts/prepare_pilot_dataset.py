"""
LawLingo Controlled Annotation Pilot Sampler.

Extracts a representative, stratified pilot of:
- 30 LegalNER gold tasks (stratified by 2023/2024/2025 and raw vs provisional suggestions).
- 30 Rhetorical Role gold tasks (stratified 2 per year x position cell across 2023-2025, positions 0-4).

Exports independent Label Studio import JSON packages for Annotator 1 and Annotator 2.
Does NOT fabricate any human annotations or mark tasks as completed.
"""

import os
import sys
import json
from collections import defaultdict
import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath("."))
from src.annotation.label_studio import parquet_to_label_studio_ner, parquet_to_label_studio_rr


def sample_ner_pilot(gold_parquet: str = "data/annotation/ner/ner_gold_test_double_annotation.parquet", n_total: int = 30):
    table = pq.read_table(gold_parquet)
    records = table.to_pylist()

    # Stratify by (year, stratum)
    buckets = defaultdict(list)
    for r in records:
        year = r["document_key"].split("_")[0]
        stratum = r.get("sampling_stratum", "RAW_UNLABELLED")
        buckets[(year, stratum)].append(r)

    # We want 10 per year (2023, 2024, 2025), split 5 RAW and 5 PROVISIONAL
    selected = []
    years = ["2023", "2024", "2025"]
    strata = ["RAW_UNLABELLED", "PROVISIONAL_SUGGESTIONS"]

    for y in years:
        for s in strata:
            candidates = buckets.get((y, s), [])
            # Pick first 5 deterministic
            selected.extend(candidates[:5])

    assert len(selected) == n_total, f"Expected {n_total} records, got {len(selected)}"
    return selected


def sample_rr_pilot(gold_parquet: str = "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet", n_total: int = 30):
    table = pq.read_table(gold_parquet)
    records = table.to_pylist()

    # Stratify by (judgment_year, paragraph_position)
    buckets = defaultdict(list)
    for r in records:
        y = r.get("judgment_year")
        p = r.get("paragraph_position")
        buckets[(y, p)].append(r)

    # 15 cells: 3 years x 5 positions, pick 2 each = 30
    selected = []
    years = [2023, 2024, 2025]
    positions = [0, 1, 2, 3, 4]

    for y in years:
        for p in positions:
            candidates = buckets.get((y, p), [])
            selected.extend(candidates[:2])

    assert len(selected) == n_total, f"Expected {n_total} records, got {len(selected)}"
    return selected


def export_pilot_imports(ner_records, rr_records, output_dir: str = "data/annotation/label_studio/pilot"):
    os.makedirs(output_dir, exist_ok=True)

    # 1. NER Pilot
    ner_temp_parquet = os.path.join(output_dir, "ner_pilot_subset.parquet")
    import pyarrow as pa
    pq.write_table(pa.Table.from_pylist(ner_records), ner_temp_parquet)

    ann1_ner = os.path.join(output_dir, "ner_pilot_annotator_1.json")
    ann2_ner = os.path.join(output_dir, "ner_pilot_annotator_2.json")

    parquet_to_label_studio_ner(ner_temp_parquet, ann1_ner, include_predictions=True, annotator_target="annotator_1")
    parquet_to_label_studio_ner(ner_temp_parquet, ann2_ner, include_predictions=True, annotator_target="annotator_2")
    os.remove(ner_temp_parquet)

    ner_manifest = {
        "task": "LegalNER",
        "pilot_size": len(ner_records),
        "annotator_1_file": ann1_ner,
        "annotator_2_file": ann2_ner,
        "sample_ids": [r["example_id"] for r in ner_records],
        "strata_distribution": {
            "2023_RAW": 5, "2023_PROVISIONAL": 5,
            "2024_RAW": 5, "2024_PROVISIONAL": 5,
            "2025_RAW": 5, "2025_PROVISIONAL": 5,
        },
    }
    with open(os.path.join(output_dir, "ner_pilot_manifest.json"), "w") as f:
        json.dump(ner_manifest, f, indent=2)

    # 2. RR Pilot
    rr_temp_parquet = os.path.join(output_dir, "rr_pilot_subset.parquet")
    pq.write_table(pa.Table.from_pylist(rr_records), rr_temp_parquet)

    ann1_rr = os.path.join(output_dir, "rr_pilot_annotator_1.json")
    ann2_rr = os.path.join(output_dir, "rr_pilot_annotator_2.json")

    parquet_to_label_studio_rr(rr_temp_parquet, ann1_rr, include_predictions=True, annotator_target="annotator_1")
    parquet_to_label_studio_rr(rr_temp_parquet, ann2_rr, include_predictions=True, annotator_target="annotator_2")
    os.remove(rr_temp_parquet)

    rr_manifest = {
        "task": "RhetoricalRoles",
        "pilot_size": len(rr_records),
        "annotator_1_file": ann1_rr,
        "annotator_2_file": ann2_rr,
        "sample_ids": [r["example_id"] for r in rr_records],
        "years": [2023, 2024, 2025],
        "positions": [0, 1, 2, 3, 4],
        "tasks_per_cell": 2,
    }
    with open(os.path.join(output_dir, "rr_pilot_manifest.json"), "w") as f:
        json.dump(rr_manifest, f, indent=2)

    print("=" * 65)
    print("CONTROLLED ANNOTATION PILOT DATASETS PREPARED")
    print("=" * 65)
    print(f"Location: {output_dir}/")
    print(f"  [+] LegalNER Pilot:         30 tasks x 2 independent annotators")
    print(f"  [+] Rhetorical Roles Pilot: 30 tasks x 2 independent annotators")
    print("=" * 65)


def main():
    ner_records = sample_ner_pilot()
    rr_records = sample_rr_pilot()
    export_pilot_imports(ner_records, rr_records)


if __name__ == "__main__":
    main()

