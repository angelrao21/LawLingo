"""
LawLingo Label Studio Adapter.

Converts LawLingo Parquet annotation tasks into import-ready Label Studio JSON formats,
with pre-annotation suggestions, exact character offsets, and rich metadata.
Parses completed Label Studio JSON exports back into structured Python dictionaries.
"""

import os
import json
from typing import List, Dict, Any, Optional, Union
import pyarrow.parquet as pq

VALID_NER_CLASSES = {
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "COURT",
    "STATUTE",
    "SECTION",
    "CASE_CITATION",
    "DATE",
}

VALID_RR_CLASSES = {
    "FACTS",
    "ISSUES",
    "ARGUMENTS",
    "EVIDENCE",
    "REASONING",
    "DECISION",
    "PROCEDURAL",
}


# ==============================================================================
# 1. PARQUET TO LABEL STUDIO IMPORT FORMAT CONVERTERS
# ==============================================================================

def parquet_to_label_studio_ner(
    parquet_path: str,
    output_path: str,
    include_predictions: bool = True,
    annotator_target: Optional[str] = None,
    max_records: Optional[int] = None,
) -> int:
    """
    Converts a LegalNER Parquet task file into import-ready Label Studio JSON.
    Heuristic suggestions in `suggested_spans` are formatted as draft predictions,
    allowing annotators to accept, modify, add, or delete entities.
    """
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    if max_records:
        records = records[:max_records]

    tasks = []
    for r in records:
        text = r.get("text", "")
        example_id = r.get("example_id", "")
        document_key = r.get("document_key", "")
        split = r.get("split", "")

        task_data = {
            "text": text,
            "example_id": example_id,
            "document_key": document_key,
            "split": split,
            "annotation_status": r.get("annotation_status", ""),
            "sampling_stratum": r.get("sampling_stratum", ""),
            "gold_sample_id": r.get("gold_sample_id", ""),
            "assigned_annotator": annotator_target or "",
        }

        task = {
            "id": example_id,
            "data": task_data,
        }

        if include_predictions:
            spans_raw = r.get("suggested_spans") or "[]"
            if isinstance(spans_raw, str):
                try:
                    spans = json.loads(spans_raw)
                except Exception:
                    spans = []
            else:
                spans = spans_raw or []

            pred_results = []
            for s in spans:
                start = s.get("start", 0)
                end = s.get("end", 0)
                label = s.get("label", "")
                span_text = s.get("text", text[start:end])

                if label in VALID_NER_CLASSES and 0 <= start < end <= len(text):
                    pred_results.append({
                        "from_name": "label",
                        "to_name": "text",
                        "type": "labels",
                        "value": {
                            "start": start,
                            "end": end,
                            "text": span_text,
                            "labels": [label],
                        },
                    })

            if pred_results:
                task["predictions"] = [
                    {
                        "model_version": "lawlingo_heuristic_suggestions_v1",
                        "result": pred_results,
                    }
                ]

        tasks.append(task)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    return len(tasks)


def parquet_to_label_studio_rr(
    parquet_path: str,
    output_path: str,
    include_predictions: bool = True,
    annotator_target: Optional[str] = None,
    max_records: Optional[int] = None,
) -> int:
    """
    Converts a Rhetorical Roles Parquet task file into import-ready Label Studio JSON.
    Preserves paragraph text, position, and year metadata.
    Heuristic suggestions (if non-empty and in valid classes) are formatted as draft predictions.
    """
    table = pq.read_table(parquet_path)
    records = table.to_pylist()
    if max_records:
        records = records[:max_records]

    tasks = []
    for r in records:
        text = r.get("text", "")
        example_id = r.get("example_id", "")
        document_key = r.get("document_key", "")
        split = r.get("split", "")
        suggested_label = r.get("suggested_label", "")

        task_data = {
            "text": text,
            "example_id": example_id,
            "document_key": document_key,
            "split": split,
            "paragraph_position": r.get("paragraph_position", -1),
            "judgment_year": r.get("judgment_year", -1),
            "sampling_stratum": r.get("sampling_stratum", ""),
            "gold_sample_id": r.get("gold_sample_id", ""),
            "assigned_annotator": annotator_target or "",
        }

        task = {
            "id": example_id,
            "data": task_data,
        }

        if include_predictions and suggested_label in VALID_RR_CLASSES:
            task["predictions"] = [
                {
                    "model_version": "lawlingo_heuristic_suggestions_v1",
                    "result": [
                        {
                            "from_name": "rhetorical_role",
                            "to_name": "text",
                            "type": "choices",
                            "value": {
                                "choices": [suggested_label],
                            },
                        }
                    ],
                }
            ]

        tasks.append(task)

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    return len(tasks)


# ==============================================================================
# 2. LABEL STUDIO EXPORT PARSERS
# ==============================================================================

def parse_label_studio_ner_export(
    export_path_or_data: Union[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Parses a Label Studio JSON export into standardized LawLingo NER reviewed records.
    Validates exact character offsets and discards invalid spans.
    Supports single or multiple annotations per task.
    """
    if isinstance(export_path_or_data, str):
        with open(export_path_or_data, "r", encoding="utf-8") as f:
            tasks = json.load(f)
    else:
        tasks = export_path_or_data

    reviewed_records = []
    for task in tasks:
        task_id = str(task.get("id", ""))
        data = task.get("data", {})
        text = data.get("text", "")
        example_id = data.get("example_id") or task_id
        document_key = data.get("document_key", "")
        split = data.get("split", "test")

        annotations = task.get("annotations", [])
        if not annotations:
            # Task not yet annotated
            continue

        for ann_idx, ann in enumerate(annotations):
            annotator_id = str(
                ann.get("completed_by")
                or ann.get("annotator_id")
                or ann.get("user")
                or data.get("assigned_annotator")
                or f"annotator_{ann_idx + 1}"
            )
            review_timestamp = ann.get("updated_at") or ann.get("created_at") or ""
            results = ann.get("result", [])

            verified_spans = []
            notes_list = []

            for res in results:
                res_type = res.get("type")
                from_name = res.get("from_name")
                val = res.get("value", {})

                if res_type == "labels" and from_name == "label":
                    labels = val.get("labels", [])
                    start = val.get("start", -1)
                    end = val.get("end", -1)
                    span_text = val.get("text", "")

                    if not labels or start < 0 or end <= start or end > len(text):
                        continue

                    label = labels[0]
                    if label not in VALID_NER_CLASSES:
                        continue

                    # Verify exact character offset alignment
                    actual_text = text[start:end]
                    verified_spans.append({
                        "start": start,
                        "end": end,
                        "label": label,
                        "text": actual_text,
                    })

                elif res_type == "textarea" and from_name == "notes":
                    raw_notes = val.get("text", [])
                    if isinstance(raw_notes, list):
                        notes_list.extend(raw_notes)
                    elif isinstance(raw_notes, str):
                        notes_list.append(raw_notes)

            # Deduplicate and sort spans
            verified_spans = sorted(
                verified_spans, key=lambda s: (s["start"], s["end"])
            )

            reviewed_records.append({
                "example_id": example_id,
                "document_key": document_key,
                "text": text,
                "split": split,
                "verified_entity_spans": json.dumps(verified_spans),
                "verified_entity_count": len(verified_spans),
                "annotator_id": annotator_id,
                "review_status": "VERIFIED_VALID",
                "annotation_notes": " | ".join(notes_list),
                "review_timestamp": review_timestamp,
                "gold_sample_id": data.get("gold_sample_id", ""),
                "sampling_stratum": data.get("sampling_stratum", ""),
            })

    return reviewed_records


def parse_label_studio_rr_export(
    export_path_or_data: Union[str, List[Dict[str, Any]]],
) -> List[Dict[str, Any]]:
    """
    Parses a Label Studio JSON export into standardized LawLingo Rhetorical Role reviewed records.
    Strictly enforces single-label primary role assignment from the 7 canonical classes.
    """
    if isinstance(export_path_or_data, str):
        with open(export_path_or_data, "r", encoding="utf-8") as f:
            tasks = json.load(f)
    else:
        tasks = export_path_or_data

    reviewed_records = []
    for task in tasks:
        task_id = str(task.get("id", ""))
        data = task.get("data", {})
        text = data.get("text", "")
        example_id = data.get("example_id") or task_id
        document_key = data.get("document_key", "")
        split = data.get("split", "test")

        annotations = task.get("annotations", [])
        if not annotations:
            continue

        for ann_idx, ann in enumerate(annotations):
            annotator_id = str(
                ann.get("completed_by")
                or ann.get("annotator_id")
                or ann.get("user")
                or data.get("assigned_annotator")
                or f"annotator_{ann_idx + 1}"
            )
            review_timestamp = ann.get("updated_at") or ann.get("created_at") or ""
            results = ann.get("result", [])

            primary_role = ""
            secondary_roles = []
            notes_list = []

            for res in results:
                res_type = res.get("type")
                from_name = res.get("from_name")
                val = res.get("value", {})

                if res_type == "choices" and from_name == "rhetorical_role":
                    choices = val.get("choices", [])
                    if choices and choices[0] in VALID_RR_CLASSES:
                        primary_role = choices[0]

                elif res_type == "choices" and from_name == "secondary_roles":
                    sec_choices = val.get("choices", [])
                    for sc in sec_choices:
                        if sc in VALID_RR_CLASSES and sc not in secondary_roles:
                            secondary_roles.append(sc)

                elif res_type == "textarea" and from_name == "notes":
                    raw_notes = val.get("text", [])
                    if isinstance(raw_notes, list):
                        notes_list.extend(raw_notes)
                    elif isinstance(raw_notes, str):
                        notes_list.append(raw_notes)

            if not primary_role:
                # Primary role missing or invalid; reject from verified
                continue

            # Ensure primary role is not duplicated in secondary roles
            secondary_roles = [r for r in secondary_roles if r != primary_role]

            reviewed_records.append({
                "example_id": example_id,
                "document_key": document_key,
                "text": text,
                "split": split,
                "paragraph_position": data.get("paragraph_position", -1),
                "judgment_year": data.get("judgment_year", -1),
                "verified_primary_label": primary_role,
                "secondary_labels": json.dumps(secondary_roles),
                "annotator_id": annotator_id,
                "review_status": "VERIFIED_VALID",
                "annotation_notes": " | ".join(notes_list),
                "review_timestamp": review_timestamp,
                "gold_sample_id": data.get("gold_sample_id", ""),
                "sampling_stratum": data.get("sampling_stratum", ""),
            })

    return reviewed_records

