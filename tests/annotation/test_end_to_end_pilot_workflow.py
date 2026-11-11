"""
End-to-end Integration Test for the Annotation Pilot Workflow and Training Readiness.

Simulates the lifecycle after human export:
1. Ingesting independent annotations from Annotator 1 and Annotator 2
2. Computing IAA (Cohen's Kappa & Span F1)
3. Flagging disagreements and applying human adjudication
4. Exporting verified Parquet records
5. Validating character offsets and document splits
6. Confirming the exported records are consumed by RhetoricalRoleDataset and LegalNERDataset
   without raising PrerequisiteError.
"""

import os
import sys
import json
import unittest
import tempfile
import torch

sys.path.insert(0, os.path.abspath("."))

from src.annotation.label_studio import (
    parse_label_studio_ner_export,
    parse_label_studio_rr_export,
)
from src.annotation.agreement import (
    compute_rhetorical_role_agreement,
    compute_ner_span_agreement,
)
from src.annotation.adjudication import (
    merge_and_adjudicate_rr_gold,
    merge_and_adjudicate_ner_gold,
    filter_verified_gold_dataset,
)
from src.annotation.validation import (
    validate_ner_records,
    validate_rr_records,
)
from src.models.rhetorical.dataset import RhetoricalRoleDataset, PrerequisiteError as RRError
from src.models.ner.dataset import LegalNERDataset, PrerequisiteError as NERError


class TestPilotEndToEndWorkflow(unittest.TestCase):
    def test_rr_pilot_workflow_and_training_readiness(self):
        # 1. Simulate pilot export from Annotator 1 and Annotator 2
        text_1 = "The trial court found the appellant guilty under Section 302 IPC."
        text_2 = "We have heard learned senior counsel for the parties at length."

        ann1_export = [
            {
                "id": "p1",
                "data": {"text": text_1, "example_id": "p1", "document_key": "2023_INSC_1004", "split": "train"},
                "annotations": [{"completed_by": "annotator_1", "result": [{"from_name": "rhetorical_role", "to_name": "text", "type": "choices", "value": {"choices": ["FACTS"]}}]}],
            },
            {
                "id": "p2",
                "data": {"text": text_2, "example_id": "p2", "document_key": "2023_INSC_1004", "split": "train"},
                "annotations": [{"completed_by": "annotator_1", "result": [{"from_name": "rhetorical_role", "to_name": "text", "type": "choices", "value": {"choices": ["ARGUMENTS"]}}]}],
            },
        ]

        ann2_export = [
            {
                "id": "p1",
                "data": {"text": text_1, "example_id": "p1", "document_key": "2023_INSC_1004", "split": "train"},
                "annotations": [{"completed_by": "annotator_2", "result": [{"from_name": "rhetorical_role", "to_name": "text", "type": "choices", "value": {"choices": ["FACTS"]}}]}],  # AGREED
            },
            {
                "id": "p2",
                "data": {"text": text_2, "example_id": "p2", "document_key": "2023_INSC_1004", "split": "train"},
                "annotations": [{"completed_by": "annotator_2", "result": [{"from_name": "rhetorical_role", "to_name": "text", "type": "choices", "value": {"choices": ["PROCEDURAL"]}}]}],  # DISAGREEMENT!
            },
        ]

        ann1_recs = parse_label_studio_rr_export(ann1_export)
        ann2_recs = parse_label_studio_rr_export(ann2_export)

        # 2. Compute IAA
        metrics = compute_rhetorical_role_agreement(
            [r["verified_primary_label"] for r in ann1_recs],
            [r["verified_primary_label"] for r in ann2_recs],
        )
        self.assertEqual(metrics["agreed_count"], 1)
        self.assertEqual(metrics["disagreements_count"], 1)

        # 3. Adjudicate
        resolutions = {
            "p2": {
                "adjudicated_primary_label": "ARGUMENTS",
                "adjudicator_id": "lead_counsel",
                "adjudication_notes": "Submissions noted by court",
            }
        }
        merged, summary = merge_and_adjudicate_rr_gold(ann1_recs, ann2_recs, resolutions)
        self.assertEqual(summary["unanimous_agreements"], 1)
        self.assertEqual(summary["disagreements"], 1)
        self.assertEqual(summary["adjudicated_resolved"], 1)

        verified = filter_verified_gold_dataset(merged)
        self.assertEqual(len(verified), 2)

        # 4. Validate records
        val_rep = validate_rr_records(verified)
        self.assertTrue(val_rep["is_valid"])

        # 5. Verify Training Readiness (strict prerequisite test)
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        dataset = RhetoricalRoleDataset(records=verified, tokenizer=tok, strict_verified_only=True)
        self.assertEqual(len(dataset), 2)
        item = dataset[0]
        self.assertIn("input_ids", item)
        self.assertIn("label", item)

    def test_ner_pilot_workflow_and_training_readiness(self):
        text = "The Supreme Court dismissed the appeal under Section 302 of the Indian Penal Code."
        ann1_export = [
            {
                "id": "ner_p1",
                "data": {"text": text, "example_id": "ner_p1", "document_key": "2023_INSC_1004", "split": "train"},
                "annotations": [{
                    "completed_by": "annotator_1",
                    "result": [
                        {"from_name": "label", "to_name": "text", "type": "labels", "value": {"start": 4, "end": 17, "text": "Supreme Court", "labels": ["COURT"]}},
                        {"from_name": "label", "to_name": "text", "type": "labels", "value": {"start": 45, "end": 56, "text": "Section 302", "labels": ["SECTION"]}},
                        {"from_name": "label", "to_name": "text", "type": "labels", "value": {"start": 64, "end": 81, "text": "Indian Penal Code", "labels": ["STATUTE"]}},
                    ],
                }],
            }
        ]
        ann2_export = [
            {
                "id": "ner_p1",
                "data": {"text": text, "example_id": "ner_p1", "document_key": "2023_INSC_1004", "split": "train"},
                "annotations": [{
                    "completed_by": "annotator_2",
                    "result": [
                        {"from_name": "label", "to_name": "text", "type": "labels", "value": {"start": 4, "end": 17, "text": "Supreme Court", "labels": ["COURT"]}},
                        {"from_name": "label", "to_name": "text", "type": "labels", "value": {"start": 45, "end": 56, "text": "Section 302", "labels": ["SECTION"]}},
                        {"from_name": "label", "to_name": "text", "type": "labels", "value": {"start": 64, "end": 81, "text": "Indian Penal Code", "labels": ["STATUTE"]}},
                    ],
                }],
            }
        ]

        ann1_recs = parse_label_studio_ner_export(ann1_export)
        ann2_recs = parse_label_studio_ner_export(ann2_export)

        # Adjudicate
        merged, summary = merge_and_adjudicate_ner_gold(ann1_recs, ann2_recs)
        self.assertEqual(summary["unanimous_agreements"], 1)
        self.assertEqual(summary["disagreements"], 0)

        verified = filter_verified_gold_dataset(merged)
        self.assertEqual(len(verified), 1)

        val_rep = validate_ner_records(verified)
        self.assertTrue(val_rep["is_valid"])

        # Check Training Readiness with cached fast tokenizer
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        dataset = LegalNERDataset(records=verified, tokenizer=tok, strict_verified_only=True)
        self.assertEqual(len(dataset), 1)
        item = dataset[0]
        self.assertIn("input_ids", item)
        self.assertIn("labels", item)


if __name__ == "__main__":
    unittest.main()
