"""
LawLingo Annotation Adjudication and Quality Control Engine.

Manages double-annotated gold evaluation datasets:
- Merges independent annotations from Annotator 1 and Annotator 2.
- Automatically flags disagreements and categorizes dispute types.
- Auto-adjudicates unanimous agreements.
- Ingests lead adjudicator resolutions for disputed tasks.
- Strictly excludes unreviewed or disputed records from verified gold datasets.
"""

from typing import List, Dict, Any, Tuple, Optional
import json

from src.annotation.agreement import (
    compute_rhetorical_role_agreement,
    compute_ner_span_agreement,
    _spans_to_tuples,
)


# ==============================================================================
# 1. RHETORICAL ROLE ADJUDICATION
# ==============================================================================

def merge_and_adjudicate_rr_gold(
    annotator_1_records: List[Dict[str, Any]],
    annotator_2_records: List[Dict[str, Any]],
    adjudicator_resolutions: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Merges independent double annotations for Rhetorical Roles.
    Returns:
      - Merged records with complete audit trail and adjudication status
      - Summary statistics of agreements, disagreements, and resolution status
    """
    adjudicator_resolutions = adjudicator_resolutions or {}
    ann2_by_id = {r["example_id"]: r for r in annotator_2_records}

    merged = []
    agreed_count = 0
    disputed_count = 0
    resolved_count = 0
    pending_count = 0

    ann1_labels = []
    ann2_labels = []

    for r1 in annotator_1_records:
        ex_id = r1["example_id"]
        r2 = ann2_by_id.get(ex_id, {})

        l1 = r1.get("verified_primary_label") or r1.get("annotator_1_primary_label") or ""
        l2 = r2.get("verified_primary_label") or r2.get("annotator_2_primary_label") or ""

        if l1 and l2:
            ann1_labels.append(l1)
            ann2_labels.append(l2)

        # Check disagreement
        if not l1 or not l2:
            is_disagreement = False
            disagreement_type = "INCOMPLETE_ANNOTATION"
            adjudication_status = "PENDING_ANNOTATION"
            adjudicated_label = ""
            pending_count += 1
        elif l1 == l2:
            is_disagreement = False
            disagreement_type = "NONE"
            adjudication_status = "AGREED"
            adjudicated_label = l1
            agreed_count += 1
        else:
            is_disagreement = True
            disagreement_type = f"DISPUTE_{l1}_VS_{l2}"
            disputed_count += 1

            # Check if adjudicator provided resolution
            res = adjudicator_resolutions.get(ex_id)
            if res and res.get("adjudicated_primary_label"):
                adjudicated_label = res["adjudicated_primary_label"]
                adjudication_status = "ADJUDICATED_RESOLVED"
                resolved_count += 1
            else:
                adjudicated_label = ""
                adjudication_status = "PENDING_ADJUDICATION"

        merged_rec = {
            "example_id": ex_id,
            "document_key": r1.get("document_key", ""),
            "text": r1.get("text", ""),
            "split": r1.get("split", "test"),
            "judgment_year": r1.get("judgment_year", -1),
            "paragraph_position": r1.get("paragraph_position", -1),
            "gold_sample_id": r1.get("gold_sample_id", ""),
            "sampling_stratum": r1.get("sampling_stratum", ""),
            # Annotator 1
            "annotator_1_id": r1.get("annotator_id") or r1.get("annotator_1_id", ""),
            "annotator_1_primary_label": l1,
            "annotator_1_secondary_labels": r1.get("secondary_labels") or r1.get("annotator_1_secondary_labels", "[]"),
            "annotator_1_notes": r1.get("annotation_notes") or r1.get("annotator_1_notes", ""),
            "annotator_1_status": "COMPLETED" if l1 else "PENDING",
            # Annotator 2
            "annotator_2_id": r2.get("annotator_id") or r2.get("annotator_2_id", ""),
            "annotator_2_primary_label": l2,
            "annotator_2_secondary_labels": r2.get("secondary_labels") or r2.get("annotator_2_secondary_labels", "[]"),
            "annotator_2_notes": r2.get("annotation_notes") or r2.get("annotator_2_notes", ""),
            "annotator_2_status": "COMPLETED" if l2 else "PENDING",
            # Disagreement and Adjudication
            "is_disagreement": is_disagreement,
            "disagreement_type": disagreement_type,
            "adjudicated_primary_label": adjudicated_label,
            "adjudicator_id": adjudicator_resolutions.get(ex_id, {}).get("adjudicator_id", ""),
            "adjudication_status": adjudication_status,
            "adjudication_notes": adjudicator_resolutions.get(ex_id, {}).get("adjudication_notes", ""),
            "review_status": "VERIFIED_VALID" if adjudication_status in {"AGREED", "ADJUDICATED_RESOLVED"} else "PENDING_REVIEW",
            "verified_primary_label": adjudicated_label if adjudication_status in {"AGREED", "ADJUDICATED_RESOLVED"} else "",
        }
        merged.append(merged_rec)

    agreement_metrics = compute_rhetorical_role_agreement(ann1_labels, ann2_labels)

    summary = {
        "total_gold_tasks": len(merged),
        "both_annotated_tasks": len(ann1_labels),
        "unanimous_agreements": agreed_count,
        "disagreements": disputed_count,
        "adjudicated_resolved": resolved_count,
        "pending_adjudication": disputed_count - resolved_count,
        "pending_annotation": pending_count,
        "verified_ready_count": agreed_count + resolved_count,
        "agreement_metrics": agreement_metrics,
    }

    return merged, summary


# ==============================================================================
# 2. LEGAL NER ADJUDICATION
# ==============================================================================

def merge_and_adjudicate_ner_gold(
    annotator_1_records: List[Dict[str, Any]],
    annotator_2_records: List[Dict[str, Any]],
    adjudicator_resolutions: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """
    Merges independent double annotations for LegalNER.
    Returns:
      - Merged records with complete audit trail and adjudication status
      - Summary statistics of span-level agreement and adjudication status
    """
    adjudicator_resolutions = adjudicator_resolutions or {}
    ann2_by_id = {r["example_id"]: r for r in annotator_2_records}

    merged = []
    agreed_count = 0
    disputed_count = 0
    resolved_count = 0
    pending_count = 0

    ann1_spans_list = []
    ann2_spans_list = []

    for r1 in annotator_1_records:
        ex_id = r1["example_id"]
        r2 = ann2_by_id.get(ex_id, {})

        s1_raw = r1.get("verified_entity_spans") or r1.get("annotator_1_spans") or "[]"
        s2_raw = r2.get("verified_entity_spans") or r2.get("annotator_2_spans") or "[]"

        ann1_status = r1.get("review_status") or r1.get("annotator_1_status", "")
        ann2_status = r2.get("review_status") or r2.get("annotator_2_status", "")

        spans1 = _spans_to_tuples(s1_raw)
        spans2 = _spans_to_tuples(s2_raw)

        if ann1_status and ann2_status:
            ann1_spans_list.append(s1_raw)
            ann2_spans_list.append(s2_raw)

        if not ann1_status or not ann2_status or ann1_status == "PENDING_REVIEW" or ann2_status == "PENDING_REVIEW":
            is_disagreement = False
            adjudication_status = "PENDING_ANNOTATION"
            adjudicated_spans = "[]"
            pending_count += 1
        elif spans1 == spans2:
            is_disagreement = False
            adjudication_status = "AGREED"
            adjudicated_spans = s1_raw
            agreed_count += 1
        else:
            is_disagreement = True
            disputed_count += 1

            res = adjudicator_resolutions.get(ex_id)
            if res and res.get("adjudicated_spans"):
                adjudicated_spans = res["adjudicated_spans"]
                adjudication_status = "ADJUDICATED_RESOLVED"
                resolved_count += 1
            else:
                adjudicated_spans = "[]"
                adjudication_status = "PENDING_ADJUDICATION"

        merged_rec = {
            "example_id": ex_id,
            "document_key": r1.get("document_key", ""),
            "text": r1.get("text", ""),
            "split": r1.get("split", "test"),
            "gold_sample_id": r1.get("gold_sample_id", ""),
            "sampling_stratum": r1.get("sampling_stratum", ""),
            # Annotator 1
            "annotator_1_id": r1.get("annotator_id") or r1.get("annotator_1_id", ""),
            "annotator_1_spans": s1_raw,
            "annotator_1_status": ann1_status or "PENDING",
            "annotator_1_notes": r1.get("annotation_notes") or r1.get("annotator_1_notes", ""),
            # Annotator 2
            "annotator_2_id": r2.get("annotator_id") or r2.get("annotator_2_id", ""),
            "annotator_2_spans": s2_raw,
            "annotator_2_status": ann2_status or "PENDING",
            "annotator_2_notes": r2.get("annotation_notes") or r2.get("annotator_2_notes", ""),
            # Adjudication
            "adjudicated_spans": adjudicated_spans,
            "adjudicator_id": adjudicator_resolutions.get(ex_id, {}).get("adjudicator_id", ""),
            "adjudication_status": adjudication_status,
            "adjudication_notes": adjudicator_resolutions.get(ex_id, {}).get("adjudication_notes", ""),
            "review_status": "VERIFIED_VALID" if adjudication_status in {"AGREED", "ADJUDICATED_RESOLVED"} else "PENDING_REVIEW",
            "verified_entity_spans": adjudicated_spans if adjudication_status in {"AGREED", "ADJUDICATED_RESOLVED"} else "[]",
            "verified_entity_count": len(_spans_to_tuples(adjudicated_spans)) if adjudication_status in {"AGREED", "ADJUDICATED_RESOLVED"} else 0,
        }
        merged.append(merged_rec)

    span_metrics = compute_ner_span_agreement(ann1_spans_list, ann2_spans_list)

    summary = {
        "total_gold_tasks": len(merged),
        "both_annotated_tasks": len(ann1_spans_list),
        "unanimous_agreements": agreed_count,
        "disagreements": disputed_count,
        "adjudicated_resolved": resolved_count,
        "pending_adjudication": disputed_count - resolved_count,
        "pending_annotation": pending_count,
        "verified_ready_count": agreed_count + resolved_count,
        "span_agreement_metrics": span_metrics,
    }

    return merged, summary


def filter_verified_gold_dataset(
    adjudicated_records: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Strict filter: returns ONLY tasks that have been verified either via unanimous agreement
    or completed adjudication. Disputed or pending tasks are completely excluded.
    """
    verified = []
    for r in adjudicated_records:
        if r.get("adjudication_status") in {"AGREED", "ADJUDICATED_RESOLVED"} and r.get("review_status") == "VERIFIED_VALID":
            verified.append(r)
    return verified

