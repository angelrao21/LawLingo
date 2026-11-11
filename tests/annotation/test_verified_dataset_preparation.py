"""
Unit tests for the Verified Dataset Preparation Pipeline.
"""

import os
import sys
import json
import unittest
import pyarrow.parquet as pq

sys.path.insert(0, os.path.abspath("."))
from src.annotation.ner_bio_converter import convert_spans_to_bio, build_bio_label_maps
from src.models.rhetorical.metrics import ROLE2ID, CANONICAL_ROLES
from scripts.prepare_verified_training_datasets import (
    compute_smoothed_class_weights,
    process_ner_verified_records,
    process_rr_verified_records,
)
from transformers import AutoTokenizer


class TestVerifiedDatasetPreparation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    def test_schema_compliance_verified_ner(self):
        p = "data/training/verified/ner_train_verified.parquet"
        self.assertTrue(os.path.exists(p))
        table = pq.read_table(p)
        expected_cols = [
            "example_id", "document_key", "split", "text",
            "verified_entity_spans", "verified_entity_count",
            "input_ids", "attention_mask", "bio_ids", "bio_tags",
            "annotator_id", "review_status", "review_timestamp"
        ]
        self.assertEqual(table.column_names, expected_cols)

    def test_schema_compliance_verified_rr(self):
        p = "data/training/verified/rr_train_verified.parquet"
        self.assertTrue(os.path.exists(p))
        table = pq.read_table(p)
        expected_cols = [
            "example_id", "document_key", "split", "paragraph_position",
            "judgment_year", "text", "verified_primary_label", "secondary_labels",
            "input_ids", "attention_mask", "label_id",
            "annotator_id", "review_status", "review_timestamp"
        ]
        self.assertEqual(table.column_names, expected_cols)

    def test_heuristic_records_strictly_excluded(self):
        records = [
            {
                "example_id": "ner_1", "document_key": "2023_INSC_1004", "split": "train",
                "text": "Heuristic sentence.", "is_heuristic_suggestion": True,
                "annotation_status": "PROVISIONAL_HEURISTIC_UNVERIFIED",
                "review_status": "PENDING_REVIEW", "suggested_spans": "[]"
            },
            {
                "example_id": "ner_2", "document_key": "2023_INSC_1004", "split": "train",
                "text": "Unlabelled sentence.", "is_heuristic_suggestion": False,
                "annotation_status": "UNLABELLED_READY_FOR_ANNOTATION",
                "review_status": "PENDING_REVIEW", "suggested_spans": "[]"
            }
        ]
        doc_splits = {"2023_INSC_1004": "train"}
        by_split, stats = process_ner_verified_records(records, self.tokenizer, doc_splits)
        self.assertEqual(stats["human_verified_count"], 0)
        self.assertEqual(stats["unlabelled_excluded"], 1)
        self.assertEqual(stats["heuristic_provisional_excluded"], 1)
        self.assertEqual(len(by_split["train"]), 0)

    def test_class_weights_imbalance_handling_no_synthetic(self):
        label_counts = {"FACTS": 100, "REASONING": 200, "DECISION": 10}
        weights = compute_smoothed_class_weights(label_counts, CANONICAL_ROLES)
        self.assertEqual(len(weights), 7)
        # Minority class DECISION should receive higher weight than majority class REASONING
        self.assertGreater(weights["DECISION"], weights["REASONING"])
        self.assertGreater(weights["DECISION"], weights["FACTS"])
        # All weights positive
        for c, w in weights.items():
            self.assertGreater(w, 0.0)


if __name__ == "__main__":
    unittest.main()

