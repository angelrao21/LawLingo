"""
LawLingo Production Annotation Queue Staging.

Stages import-ready production annotation queues:
1. Remaining Gold Evaluation tasks (isolated test double-annotation subset):
   - LegalNER: 470 tasks x 2 independent annotators
   - Rhetorical Roles: 570 tasks x 2 independent annotators
2. Training and Validation single-annotator queues:
   - Batch 1 priority batches (1,000 tasks each for rapid training initiation)
   - Full training queues (6,960 NER, 8,655 RR)
   - Full validation queues (1,488 NER, 1,838 RR)
3. Complete provenance preservation and test set isolation.
"""

import os
import sys
import json
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath("."))
from src.annotation.label_studio import parquet_to_label_studio_ner, parquet_to_label_studio_rr


def main():
    base_out = "data/annotation/label_studio/production"
    ner_out = os.path.join(base_out, "ner")
    rr_out = os.path.join(base_out, "rhetorical_roles")
    os.makedirs(ner_out, exist_ok=True)
    os.makedirs(rr_out, exist_ok=True)

    print("=" * 65)
    print("STAGING PRODUCTION ANNOTATION QUEUES")
    print("=" * 65)

    # ---------------------------------------------------------
    # 1. LEGAL NER: REMAINING GOLD (470 tasks)
    # ---------------------------------------------------------
    ner_pilot_manifest = "data/annotation/label_studio/pilot/ner_pilot_manifest.json"
    with open(ner_pilot_manifest) as f:
        ner_pilot_ids = set(json.load(f)["sample_ids"])

    ner_gold_all = pq.read_table("data/annotation/ner/ner_gold_test_double_annotation.parquet").to_pylist()
    ner_gold_rem = [r for r in ner_gold_all if r["example_id"] not in ner_pilot_ids]

    ner_rem_parquet = os.path.join(ner_out, "ner_gold_remaining.parquet")
    pq.write_table(pa.Table.from_pylist(ner_gold_rem), ner_rem_parquet)

    ann1_ner_rem = os.path.join(ner_out, "ner_gold_remaining_annotator_1.json")
    ann2_ner_rem = os.path.join(ner_out, "ner_gold_remaining_annotator_2.json")
    parquet_to_label_studio_ner(ner_rem_parquet, ann1_ner_rem, include_predictions=True, annotator_target="annotator_1")
    parquet_to_label_studio_ner(ner_rem_parquet, ann2_ner_rem, include_predictions=True, annotator_target="annotator_2")
    os.remove(ner_rem_parquet)
    print(f"  [+] Staged remaining NER Gold: {len(ner_gold_rem)} tasks x 2 annotators")

    # ---------------------------------------------------------
    # 2. LEGAL NER: TRAINING QUEUES (Batch 1 & Full)
    # ---------------------------------------------------------
    ner_train_parquet = "data/annotation/ner/ner_train_tasks.parquet"
    ner_train_b1 = os.path.join(ner_out, "ner_train_batch_1.json")
    ner_train_full = os.path.join(ner_out, "ner_train_full.json")
    parquet_to_label_studio_ner(ner_train_parquet, ner_train_b1, include_predictions=True, max_records=1000)
    parquet_to_label_studio_ner(ner_train_parquet, ner_train_full, include_predictions=True)
    print("  [+] Staged NER Training: Batch 1 (1,000 tasks) and Full (6,960 tasks)")

    # ---------------------------------------------------------
    # 3. LEGAL NER: VALIDATION QUEUE
    # ---------------------------------------------------------
    ner_val_parquet = "data/annotation/ner/ner_val_tasks.parquet"
    ner_val_full = os.path.join(ner_out, "ner_val_full.json")
    parquet_to_label_studio_ner(ner_val_parquet, ner_val_full, include_predictions=True)
    print("  [+] Staged NER Validation: Full (1,488 tasks)")

    # ---------------------------------------------------------
    # 4. RHETORICAL ROLES: REMAINING GOLD (570 tasks)
    # ---------------------------------------------------------
    rr_pilot_manifest = "data/annotation/label_studio/pilot/rr_pilot_manifest.json"
    with open(rr_pilot_manifest) as f:
        rr_pilot_ids = set(json.load(f)["sample_ids"])

    rr_gold_all = pq.read_table("data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet").to_pylist()
    rr_gold_rem = [r for r in rr_gold_all if r["example_id"] not in rr_pilot_ids]

    rr_rem_parquet = os.path.join(rr_out, "rr_gold_remaining.parquet")
    pq.write_table(pa.Table.from_pylist(rr_gold_rem), rr_rem_parquet)

    ann1_rr_rem = os.path.join(rr_out, "rr_gold_remaining_annotator_1.json")
    ann2_rr_rem = os.path.join(rr_out, "rr_gold_remaining_annotator_2.json")
    parquet_to_label_studio_rr(rr_rem_parquet, ann1_rr_rem, include_predictions=True, annotator_target="annotator_1")
    parquet_to_label_studio_rr(rr_rem_parquet, ann2_rr_rem, include_predictions=True, annotator_target="annotator_2")
    os.remove(rr_rem_parquet)
    print(f"  [+] Staged remaining RR Gold: {len(rr_gold_rem)} tasks x 2 annotators")

    # ---------------------------------------------------------
    # 5. RHETORICAL ROLES: TRAINING QUEUES (Batch 1 & Full)
    # ---------------------------------------------------------
    rr_train_parquet = "data/annotation/rhetorical_roles/rr_train_tasks.parquet"
    rr_train_b1 = os.path.join(rr_out, "rr_train_batch_1.json")
    rr_train_full = os.path.join(rr_out, "rr_train_full.json")
    parquet_to_label_studio_rr(rr_train_parquet, rr_train_b1, include_predictions=True, max_records=1000)
    parquet_to_label_studio_rr(rr_train_parquet, rr_train_full, include_predictions=True)
    print("  [+] Staged RR Training: Batch 1 (1,000 tasks) and Full (8,655 tasks)")

    # ---------------------------------------------------------
    # 6. RHETORICAL ROLES: VALIDATION QUEUE
    # ---------------------------------------------------------
    rr_val_parquet = "data/annotation/rhetorical_roles/rr_val_tasks.parquet"
    rr_val_full = os.path.join(rr_out, "rr_val_full.json")
    parquet_to_label_studio_rr(rr_val_parquet, rr_val_full, include_predictions=True)
    print("  [+] Staged RR Validation: Full (1,838 tasks)")

    # Write Manifest
    manifest = {
        "status": "STAGED_READY_FOR_ANNOTATION",
        "legal_ner": {
            "remaining_gold_eval": {"count": len(ner_gold_rem), "annotator_1": ann1_ner_rem, "annotator_2": ann2_ner_rem},
            "training_batch_1": {"count": 1000, "file": ner_train_b1},
            "training_full": {"count": 6960, "file": ner_train_full},
            "validation_full": {"count": 1488, "file": ner_val_full},
        },
        "rhetorical_roles": {
            "remaining_gold_eval": {"count": len(rr_gold_rem), "annotator_1": ann1_rr_rem, "annotator_2": ann2_rr_rem},
            "training_batch_1": {"count": 1000, "file": rr_train_b1},
            "training_full": {"count": 8655, "file": rr_train_full},
            "validation_full": {"count": 1838, "file": rr_val_full},
        },
    }
    with open(os.path.join(base_out, "production_annotation_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print("\n" + "=" * 65)
    print(f"PRODUCTION QUEUES STAGED UNDER: {base_out}/")
    print("Manifest: production_annotation_manifest.json")
    print("=" * 65)


if __name__ == "__main__":
    main()

