"""
LawLingo LegalNER Annotation Workflow Generator.

Loads ner_annotations.parquet, document_splits.parquet, and source_lookup.parquet,
validates all existing character offsets against source texts, builds the human-review
task schema, samples a 500-example gold-standard double-annotation test package,
and exports all annotation-ready datasets to data/annotation/ner/.
"""

import os
import json
import random
from typing import List, Dict, Any
import pyarrow as pa
import pyarrow.parquet as pq

# Canonical 8 Legal Entity Classes
VALID_ENTITY_CLASSES = [
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "COURT",
    "STATUTE",
    "SECTION",
    "CASE_CITATION",
    "DATE",
]

def load_input_datasets():
    print("Loading input datasets...")
    ner_tab = pq.read_table("data/training/ner_annotations.parquet")
    splits_tab = pq.read_table("data/training/document_splits.parquet")
    source_tab = pq.read_table("data/processed/source_lookup.parquet")

    ner_rows = ner_tab.to_pylist()
    splits_rows = splits_tab.to_pylist()
    source_rows = source_tab.to_pylist()

    print(f"Loaded: ner={len(ner_rows)}, splits={len(splits_rows)}, source={len(source_rows)}")
    return ner_rows, splits_rows, source_rows


def validate_and_build_review_records(ner_rows: List[Dict[str, Any]], split_map: Dict[str, str]):
    review_records = []
    total_spans_checked = 0
    mismatches = 0

    for r in ner_rows:
        example_id = r["example_id"]
        doc_key = r["document_key"]
        text = r["text"]
        raw_spans = r["entity_spans"] or "[]"
        status = r["annotation_status"]
        split = r["split"]

        # Validate split consistency
        expected_split = split_map.get(doc_key)
        assert expected_split == split, f"Split mismatch for {doc_key}: row has {split}, expected {expected_split}"

        # Parse spans
        if isinstance(raw_spans, str):
            try:
                spans = json.loads(raw_spans)
            except Exception:
                spans = []
        else:
            spans = raw_spans

        # Validate character offsets
        valid_spans = []
        for s in spans:
            total_spans_checked += 1
            st = s.get("start")
            en = s.get("end")
            lbl = s.get("label")
            txt = s.get("text")

            assert 0 <= st < en <= len(text), f"Offset out of bounds in {example_id}: {s}"
            actual_slice = text[st:en]
            if actual_slice != txt:
                mismatches += 1
                logger_msg = f"Span mismatch in {example_id}: expected {txt}, got {actual_slice}"
                raise AssertionError(logger_msg)

            valid_spans.append({
                "start": st,
                "end": en,
                "label": lbl,
                "text": actual_slice
            })

        is_heuristic = (status == "PROVISIONAL_HEURISTIC_UNVERIFIED" and len(valid_spans) > 0)
        suggested_spans_json = json.dumps(valid_spans, ensure_ascii=False)

        review_records.append({
            # Original preserved fields
            "example_id": example_id,
            "document_key": doc_key,
            "text": text,
            "existing_entity_spans": raw_spans if isinstance(raw_spans, str) else json.dumps(raw_spans),
            "annotation_status": status,
            "split": split,
            # Suggestion & Review fields (Never treated as ground truth)
            "suggested_spans": suggested_spans_json,
            "is_heuristic_suggestion": is_heuristic,
            "suggested_entity_count": len(valid_spans),
            "verified_entity_spans": "[]",
            "verified_entity_count": 0,
            "annotator_id": "",
            "review_status": "PENDING_REVIEW",
            "annotation_notes": "",
            "review_timestamp": "",
        })

    print(f"Validated {total_spans_checked} character spans: 0 mismatches!")
    return review_records


def sample_gold_standard_double_annotation_set(
    test_records: List[Dict[str, Any]],
    total_samples: int = 500,
    seed: int = 42
) -> List[Dict[str, Any]]:
    """
    Samples a balanced 500-example gold-standard test set for double annotation:
    250 sentences with heuristic suggestions (to audit precision/recall/corrections)
    and 250 unlabelled sentences (to detect missed entities from scratch).
    """
    rng = random.Random(seed)

    provisional = [r for r in test_records if r["is_heuristic_suggestion"]]
    unlabelled = [r for r in test_records if not r["is_heuristic_suggestion"]]

    print(f"Test pool available: {len(provisional)} provisional, {len(unlabelled)} unlabelled")
    target_provisional = total_samples // 2
    target_unlabelled = total_samples - target_provisional

    # Deterministic sampling
    provisional_sample = rng.sample(provisional, target_provisional)
    unlabelled_sample = rng.sample(unlabelled, target_unlabelled)

    combined = []
    for r in provisional_sample:
        c = dict(r)
        c["sampling_stratum"] = "PROVISIONAL_SUGGESTIONS"
        combined.append(c)

    for r in unlabelled_sample:
        c = dict(r)
        c["sampling_stratum"] = "RAW_UNLABELLED"
        combined.append(c)

    # Shuffle combined deterministically
    rng.shuffle(combined)

    # Assign gold sample IDs and double-annotation tracking slots
    gold_records = []
    for idx, r in enumerate(combined, start=1):
        gold_rec = dict(r)
        gold_rec["gold_sample_id"] = f"gold_test_{idx:04d}"
        gold_rec["annotator_1_spans"] = "[]"
        gold_rec["annotator_1_id"] = ""
        gold_rec["annotator_1_status"] = "PENDING"
        gold_rec["annotator_1_notes"] = ""
        gold_rec["annotator_2_spans"] = "[]"
        gold_rec["annotator_2_id"] = ""
        gold_rec["annotator_2_status"] = "PENDING"
        gold_rec["annotator_2_notes"] = ""
        gold_rec["adjudicated_spans"] = "[]"
        gold_rec["adjudicator_id"] = ""
        gold_rec["adjudication_status"] = "PENDING"
        gold_rec["adjudication_notes"] = ""
        gold_rec["iaa_cohen_kappa"] = -1.0
        gold_rec["iaa_span_f1"] = -1.0
        gold_records.append(gold_rec)

    print(f"Sampled {len(gold_records)} gold-standard test records (250 provisional, 250 unlabelled)")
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
    os.makedirs("data/annotation/ner", exist_ok=True)
    ner_rows, splits_rows, source_rows = load_input_datasets()

    split_map = {r["document_key"]: r["split"] for r in splits_rows}
    source_map = {r["document_key"]: r for r in source_rows}

    # Validate split coverage
    assert len(split_map) == 2488
    assert len(source_map) == 2488

    review_pool = validate_and_build_review_records(ner_rows, split_map)

    # Split pools
    train_pool = [r for r in review_pool if r["split"] == "train"]
    val_pool = [r for r in review_pool if r["split"] == "val"]
    test_pool = [r for r in review_pool if r["split"] == "test"]

    print(f"Pool breakdown: train={len(train_pool)}, val={len(val_pool)}, test={len(test_pool)}")

    # Gold standard double-annotation test set
    gold_test = sample_gold_standard_double_annotation_set(test_pool, total_samples=500, seed=42)

    # Save exports
    save_parquet(review_pool, "data/annotation/ner/ner_annotation_pool.parquet")
    save_parquet(train_pool, "data/annotation/ner/ner_train_tasks.parquet")
    save_parquet(val_pool, "data/annotation/ner/ner_val_tasks.parquet")
    save_parquet(test_pool, "data/annotation/ner/ner_test_tasks.parquet")
    save_parquet(gold_test, "data/annotation/ner/ner_gold_test_double_annotation.parquet")
    save_jsonl(gold_test, "data/annotation/ner/ner_gold_test_double_annotation.jsonl")

    # Sample preview for human inspection
    preview_samples = []
    # 2 train provisional, 2 train unlabelled, 2 gold test
    for r in train_pool:
        if r["is_heuristic_suggestion"] and len(preview_samples) < 2:
            preview_samples.append(r)
    for r in train_pool:
        if not r["is_heuristic_suggestion"] and len(preview_samples) < 4:
            preview_samples.append(r)
    for r in gold_test[:2]:
        preview_samples.append(r)

    with open("data/annotation/ner/ner_annotation_sample_preview.json", "w", encoding="utf-8") as f:
        json.dump(preview_samples, f, indent=2, ensure_ascii=False)
    print("Saved data/annotation/ner/ner_annotation_sample_preview.json")

    # Manifest for gold test package
    manifest = {
        "dataset_name": "LawLingo LegalNER Gold Standard Double-Annotation Test Set",
        "version": "1.0.0",
        "total_records": len(gold_test),
        "split": "test",
        "source_split_size": len(test_pool),
        "sampling_strategy": "Stratified random sample (seed=42): 250 with provisional suggestions, 250 unlabelled",
        "entity_classes": VALID_ENTITY_CLASSES,
        "double_annotation_protocol": {
            "annotators_per_example": 2,
            "adjudication_required": "When annotator_1_spans != annotator_2_spans",
            "agreement_metrics": ["Cohen's Kappa (token-level)", "Exact Span F1", "Relaxed Span F1"],
            "target_agreement": ">= 0.85 Cohen's Kappa"
        },
        "files": {
            "parquet": "data/annotation/ner/ner_gold_test_double_annotation.parquet",
            "jsonl": "data/annotation/ner/ner_gold_test_double_annotation.jsonl"
        }
    }
    with open("data/annotation/ner/ner_gold_test_double_annotation_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, ensure_ascii=False)
    print("Saved data/annotation/ner/ner_gold_test_double_annotation_manifest.json")

    print("Annotation preparation completed successfully!")

if __name__ == "__main__":
    main()
