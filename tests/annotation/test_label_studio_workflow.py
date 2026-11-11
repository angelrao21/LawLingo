"""
Unit tests for LawLingo Label Studio Annotation Workflow, Agreement, and Adjudication.
"""

import sys
import os
import unittest
import json
import tempfile

sys.path.insert(0, os.path.abspath("."))

from src.annotation.label_studio import (
    parquet_to_label_studio_ner,
    parquet_to_label_studio_rr,
    parse_label_studio_ner_export,
    parse_label_studio_rr_export,
    VALID_NER_CLASSES,
    VALID_RR_CLASSES,
)
from src.annotation.agreement import (
    compute_rhetorical_role_agreement,
    compute_ner_span_agreement,
    compute_ner_character_kappa,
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


class TestLabelStudioConversion(unittest.TestCase):
    def test_ner_import_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = os.path.join(tmpdir, "ner_import.json")
            n = parquet_to_label_studio_ner(
                "data/annotation/ner/ner_gold_test_double_annotation.parquet",
                out_json,
                max_records=5,
            )
            self.assertEqual(n, 5)
            with open(out_json) as f:
                tasks = json.load(f)
            self.assertEqual(len(tasks), 5)
            self.assertIn("data", tasks[0])
            self.assertIn("text", tasks[0]["data"])
            self.assertIn("example_id", tasks[0]["data"])

    def test_rr_import_generation(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            out_json = os.path.join(tmpdir, "rr_import.json")
            n = parquet_to_label_studio_rr(
                "data/annotation/rhetorical_roles/rr_gold_test_double_annotation.parquet",
                out_json,
                max_records=5,
            )
            self.assertEqual(n, 5)
            with open(out_json) as f:
                tasks = json.load(f)
            self.assertEqual(len(tasks), 5)
            self.assertIn("data", tasks[0])
            self.assertIn("paragraph_position", tasks[0]["data"])

    def test_parse_ner_export(self):
        raw_text = "The Supreme Court dismissed the appeal under Section 302."
        sample_export = [
            {
                "id": "task_1",
                "data": {
                    "text": raw_text,
                    "example_id": "ex_1",
                    "document_key": "2023_INSC_1004",
                    "split": "test",
                },
                "annotations": [
                    {
                        "completed_by": 101,
                        "result": [
                            {
                                "from_name": "label",
                                "to_name": "text",
                                "type": "labels",
                                "value": {
                                    "start": 4,
                                    "end": 17,
                                    "text": "Supreme Court",
                                    "labels": ["COURT"],
                                },
                            },
                            {
                                "from_name": "label",
                                "to_name": "text",
                                "type": "labels",
                                "value": {
                                    "start": 45,
                                    "end": 56,
                                    "text": "Section 302",
                                    "labels": ["SECTION"],
                                },
                            },
                            {
                                "from_name": "notes",
                                "to_name": "text",
                                "type": "textarea",
                                "value": {"text": ["Clear statutory reference"]},
                            },
                        ],
                    }
                ],
            }
        ]
        parsed = parse_label_studio_ner_export(sample_export)
        self.assertEqual(len(parsed), 1)
        r = parsed[0]
        self.assertEqual(r["example_id"], "ex_1")
        self.assertEqual(r["review_status"], "VERIFIED_VALID")
        spans = json.loads(r["verified_entity_spans"])
        self.assertEqual(len(spans), 2)
        self.assertEqual(spans[0]["label"], "COURT")
        self.assertEqual(spans[0]["text"], "Supreme Court")
        self.assertEqual(spans[1]["label"], "SECTION")
        self.assertEqual(spans[1]["text"], "Section 302")

    def test_parse_rr_export_single_label_enforced(self):
        sample_export = [
            {
                "id": "rr_1",
                "data": {
                    "text": "In the result, the appeal is dismissed with no order as to costs.",
                    "example_id": "rr_ex_1",
                    "document_key": "2023_INSC_1004",
                    "split": "test",
                },
                "annotations": [
                    {
                        "completed_by": 202,
                        "result": [
                            {
                                "from_name": "rhetorical_role",
                                "to_name": "text",
                                "type": "choices",
                                "value": {"choices": ["DECISION"]},
                            },
                            {
                                "from_name": "secondary_roles",
                                "to_name": "text",
                                "type": "choices",
                                "value": {"choices": ["REASONING"]},
                            },
                        ],
                    }
                ],
            }
        ]
        parsed = parse_label_studio_rr_export(sample_export)
        self.assertEqual(len(parsed), 1)
        r = parsed[0]
        self.assertEqual(r["verified_primary_label"], "DECISION")
        self.assertEqual(json.loads(r["secondary_labels"]), ["REASONING"])
        self.assertEqual(r["review_status"], "VERIFIED_VALID")


class TestInterAnnotatorAgreement(unittest.TestCase):
    def test_rr_perfect_agreement(self):
        labels_1 = ["FACTS", "ISSUES", "DECISION", "ARGUMENTS"]
        labels_2 = ["FACTS", "ISSUES", "DECISION", "ARGUMENTS"]
        res = compute_rhetorical_role_agreement(labels_1, labels_2)
        self.assertEqual(res["observed_agreement"], 1.0)
        self.assertEqual(res["cohen_kappa"], 1.0)
        self.assertEqual(res["disagreements_count"], 0)

    def test_rr_disagreement_kappa(self):
        labels_1 = ["FACTS", "ISSUES", "DECISION", "REASONING"]
        labels_2 = ["FACTS", "ARGUMENTS", "DECISION", "FACTS"]
        res = compute_rhetorical_role_agreement(labels_1, labels_2)
        self.assertEqual(res["observed_agreement"], 0.5)
        self.assertLess(res["cohen_kappa"], 0.5)
        self.assertEqual(res["disagreements_count"], 2)

    def test_ner_span_agreement(self):
        spans_1 = [
            [{"start": 0, "end": 10, "label": "COURT", "text": "High Court"}],
            [{"start": 5, "end": 16, "label": "STATUTE", "text": "CrPC, 1973"}],
        ]
        spans_2 = [
            [{"start": 0, "end": 10, "label": "COURT", "text": "High Court"}],
            [{"start": 5, "end": 16, "label": "STATUTE", "text": "CrPC, 1973"}],
        ]
        res = compute_ner_span_agreement(spans_1, spans_2)
        self.assertEqual(res["exact_f1"], 1.0)
        self.assertEqual(res["exact_matches"], 2)


class TestAdjudicationAndFiltering(unittest.TestCase):
    def test_rr_adjudication_resolution(self):
        ann1 = [
            {"example_id": "e1", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "FACTS"},
            {"example_id": "e2", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "ISSUES"},
        ]
        ann2 = [
            {"example_id": "e1", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "FACTS"},
            {"example_id": "e2", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "ARGUMENTS"},  # Disagreement!
        ]
        resolutions = {
            "e2": {
                "adjudicated_primary_label": "ISSUES",
                "adjudicator_id": "lead_lawyer",
                "adjudication_notes": "Framed question by bench",
            }
        }
        merged, summary = merge_and_adjudicate_rr_gold(ann1, ann2, resolutions)
        self.assertEqual(summary["unanimous_agreements"], 1)
        self.assertEqual(summary["disagreements"], 1)
        self.assertEqual(summary["adjudicated_resolved"], 1)
        self.assertEqual(summary["verified_ready_count"], 2)

        verified = filter_verified_gold_dataset(merged)
        self.assertEqual(len(verified), 2)
        self.assertEqual(verified[0]["verified_primary_label"], "FACTS")
        self.assertEqual(verified[1]["verified_primary_label"], "ISSUES")

    def test_unresolved_dispute_excluded_from_verified(self):
        ann1 = [
            {"example_id": "e1", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "FACTS"},
            {"example_id": "e2", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "REASONING"},
        ]
        ann2 = [
            {"example_id": "e1", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "FACTS"},
            {"example_id": "e2", "document_key": "2023_INSC_1004", "split": "test", "verified_primary_label": "ARGUMENTS"},
        ]
        merged, summary = merge_and_adjudicate_rr_gold(ann1, ann2, adjudicator_resolutions=None)
        self.assertEqual(summary["unanimous_agreements"], 1)
        self.assertEqual(summary["pending_adjudication"], 1)

        # e2 must be excluded from verified evaluation set
        verified = filter_verified_gold_dataset(merged)
        self.assertEqual(len(verified), 1)
        self.assertEqual(verified[0]["example_id"], "e1")


class TestAnnotationValidation(unittest.TestCase):
    def test_validate_ner_records_pass(self):
        records = [
            {
                "example_id": "test_ex_1",
                "document_key": "2023_INSC_1004",
                "split": "train",
                "text": "The Supreme Court heard the matter.",
                "review_status": "VERIFIED_VALID",
                "annotator_id": "ann_1",
                "verified_entity_spans": json.dumps([{"start": 4, "end": 17, "label": "COURT", "text": "Supreme Court"}]),
            }
        ]
        report = validate_ner_records(records)
        self.assertTrue(report["is_valid"])
        self.assertEqual(report["total_spans"], 1)
        self.assertEqual(report["text_mismatches"], 0)

    def test_validate_ner_records_detects_mismatch(self):
        records = [
            {
                "example_id": "test_ex_2",
                "document_key": "2023_INSC_1004",
                "split": "train",
                "text": "The Supreme Court heard the matter.",
                "review_status": "VERIFIED_VALID",
                "annotator_id": "ann_1",
                "verified_entity_spans": json.dumps([{"start": 4, "end": 10, "label": "COURT", "text": "Supreme Court"}]),  # offset 4:10 is 'Supreme', mismatch!
            }
        ]
        report = validate_ner_records(records)
        self.assertFalse(report["is_valid"])
        self.assertGreater(report["text_mismatches"], 0)

    def test_validate_rr_records_pass(self):
        records = [
            {
                "example_id": "rr_test_1",
                "document_key": "2023_INSC_1004",
                "split": "train",
                "text": "Paragraph text.",
                "review_status": "VERIFIED_VALID",
                "annotator_id": "ann_2",
                "verified_primary_label": "FACTS",
            }
        ]
        report = validate_rr_records(records)
        self.assertTrue(report["is_valid"])


if __name__ == "__main__":
    unittest.main()

