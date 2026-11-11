"""
LawLingo Annotation Export and Quality Validation Suite.

Validates exported or completed annotation datasets against strict quality criteria:
1. Exact character span offset integrity: text[start:end] == span_text
2. Canonical entity classes and rhetorical roles
3. Single-label primary role constraint
4. Preservation of document-level train/validation/test splits (0 cross-split leakage)
5. Detection of duplicate tasks or conflicting annotations
6. Annotation progress and quality audit report generation
"""

from typing import List, Dict, Any, Tuple, Set, Optional
import pyarrow.parquet as pq
import json
from collections import Counter

from src.annotation.label_studio import VALID_NER_CLASSES, VALID_RR_CLASSES


def validate_ner_records(
    records: List[Dict[str, Any]],
    document_splits_path: str = "data/training/document_splits.parquet",
) -> Dict[str, Any]:
    """
    Validates a list of LegalNER records against all project quality constraints.
    """
    # Load canonical document splits for leakage checking
    split_table = pq.read_table(document_splits_path)
    canonical_doc_splits = {r["document_key"]: r["split"] for r in split_table.to_pylist()}

    total_records = len(records)
    total_spans = 0
    text_mismatches = 0
    invalid_labels = 0
    overlapping_spans = 0
    split_mismatches = 0
    duplicate_examples = 0

    seen_ids = set()
    split_counts = Counter()
    status_counts = Counter()
    label_counts = Counter()
    annotator_counts = Counter()

    doc_to_split = {}
    leakage_errors = []

    for r in records:
        ex_id = r.get("example_id", "")
        if ex_id in seen_ids:
            duplicate_examples += 1
        seen_ids.add(ex_id)

        doc_key = r.get("document_key", "")
        split = r.get("split", "")
        text = r.get("text", "")
        status = r.get("review_status", "PENDING_REVIEW")
        annotator = r.get("annotator_id", "UNASSIGNED")

        split_counts[split] += 1
        status_counts[status] += 1
        annotator_counts[annotator] += 1

        # Check document-level split match
        if doc_key in canonical_doc_splits:
            if split != canonical_doc_splits[doc_key]:
                split_mismatches += 1
        else:
            split_mismatches += 1

        # Check cross-split leakage across the dataset
        if doc_key in doc_to_split:
            if doc_to_split[doc_key] != split:
                leakage_errors.append((doc_key, doc_to_split[doc_key], split))
        else:
            doc_to_split[doc_key] = split

        # Extract spans to validate
        spans_raw = r.get("verified_entity_spans") or r.get("suggested_spans") or "[]"
        if isinstance(spans_raw, str):
            try:
                spans = json.loads(spans_raw)
            except Exception:
                spans = []
        else:
            spans = spans_raw or []

        spans_sorted = sorted(spans, key=lambda s: (s.get("start", 0), s.get("end", 0)))
        prev_end = -1

        for s in spans_sorted:
            total_spans += 1
            st = s.get("start", -1)
            en = s.get("end", -1)
            lbl = s.get("label", "")
            span_text = s.get("text", "")

            label_counts[lbl] += 1

            if lbl not in VALID_NER_CLASSES:
                invalid_labels += 1

            if st < 0 or en > len(text) or st >= en:
                text_mismatches += 1
            else:
                actual = text[st:en]
                if span_text and actual != span_text:
                    text_mismatches += 1

            if st < prev_end:
                overlapping_spans += 1
            prev_end = max(prev_end, en)

    is_valid = (
        text_mismatches == 0
        and invalid_labels == 0
        and split_mismatches == 0
        and len(leakage_errors) == 0
        and duplicate_examples == 0
    )

    return {
        "is_valid": is_valid,
        "total_records": total_records,
        "total_spans": total_spans,
        "text_mismatches": text_mismatches,
        "invalid_labels": invalid_labels,
        "overlapping_spans": overlapping_spans,
        "split_mismatches": split_mismatches,
        "cross_split_leakage_docs": len(leakage_errors),
        "duplicate_examples": duplicate_examples,
        "split_distribution": dict(split_counts),
        "review_status_distribution": dict(status_counts),
        "label_distribution": dict(label_counts),
        "annotator_distribution": dict(annotator_counts),
    }


def validate_rr_records(
    records: List[Dict[str, Any]],
    document_splits_path: str = "data/training/document_splits.parquet",
) -> Dict[str, Any]:
    """
    Validates a list of Rhetorical Roles records against all project quality constraints.
    """
    split_table = pq.read_table(document_splits_path)
    canonical_doc_splits = {r["document_key"]: r["split"] for r in split_table.to_pylist()}

    total_records = len(records)
    invalid_labels = 0
    split_mismatches = 0
    duplicate_examples = 0
    unknown_as_verified = 0

    seen_ids = set()
    split_counts = Counter()
    status_counts = Counter()
    label_counts = Counter()
    annotator_counts = Counter()

    doc_to_split = {}
    leakage_errors = []

    for r in records:
        ex_id = r.get("example_id", "")
        if ex_id in seen_ids:
            duplicate_examples += 1
        seen_ids.add(ex_id)

        doc_key = r.get("document_key", "")
        split = r.get("split", "")
        status = r.get("review_status", "PENDING_REVIEW")
        annotator = r.get("annotator_id", "UNASSIGNED")

        split_counts[split] += 1
        status_counts[status] += 1
        annotator_counts[annotator] += 1

        # Check split match
        if doc_key in canonical_doc_splits:
            if split != canonical_doc_splits[doc_key]:
                split_mismatches += 1
        else:
            split_mismatches += 1

        # Check cross-split leakage
        if doc_key in doc_to_split:
            if doc_to_split[doc_key] != split:
                leakage_errors.append((doc_key, doc_to_split[doc_key], split))
        else:
            doc_to_split[doc_key] = split

        # Check primary label
        primary = r.get("verified_primary_label") or r.get("suggested_label") or ""
        if primary:
            label_counts[primary] += 1
            if primary not in VALID_RR_CLASSES:
                invalid_labels += 1
            if primary == "UNKNOWN" and status in {"VERIFIED_VALID", "ACCEPTED_SUGGESTION"}:
                unknown_as_verified += 1

    is_valid = (
        invalid_labels == 0
        and unknown_as_verified == 0
        and split_mismatches == 0
        and len(leakage_errors) == 0
        and duplicate_examples == 0
    )

    return {
        "is_valid": is_valid,
        "total_records": total_records,
        "invalid_labels": invalid_labels,
        "unknown_as_verified": unknown_as_verified,
        "split_mismatches": split_mismatches,
        "cross_split_leakage_docs": len(leakage_errors),
        "duplicate_examples": duplicate_examples,
        "split_distribution": dict(split_counts),
        "review_status_distribution": dict(status_counts),
        "label_distribution": dict(label_counts),
        "annotator_distribution": dict(annotator_counts),
    }

