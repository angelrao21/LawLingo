"""
Unit and Integration Tests for LawLingo LegalNER Model Fine-Tuning Pipeline.
"""

import json
import unittest
import torch
from transformers import AutoTokenizer

from src.models.ner import (
    LegalNERDataset,
    PrerequisiteError,
    LegalNERTrainer,
    compute_entity_metrics,
    extract_entities_from_bio,
    HeuristicLegalNERBaseline,
)
from src.annotation.ner_bio_converter import build_bio_label_maps, VALID_ENTITY_CLASSES


class TestLegalNERPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        cls.label2id, cls.id2label = build_bio_label_maps(VALID_ENTITY_CLASSES)

    def test_prerequisite_enforcement_unverified_records_fail(self):
        """Ensures that training on unreviewed/provisional records raises PrerequisiteError."""
        unverified_records = [
            {
                "example_id": "unverified_01",
                "text": "The High Court delivered judgment.",
                "suggested_spans": json.dumps([{"start": 4, "end": 14, "label": "COURT", "text": "High Court"}]),
                "verified_entity_spans": "[]",
                "review_status": "PENDING_REVIEW",  # unreviewed
            }
        ]
        with self.assertRaises(PrerequisiteError):
            LegalNERDataset(unverified_records, self.tokenizer, strict_verified_only=True)

    def test_verified_dataset_tensor_shapes_and_masking(self):
        """Tests that verified records are properly encoded with special token masking (-100)."""
        verified_records = [
            {
                "example_id": "verified_01",
                "text": "High Court whether justified in dismissing appeal under Section 302 of IPC.",
                "verified_entity_spans": json.dumps([
                    {"start": 0, "end": 10, "label": "COURT", "text": "High Court"},
                    {"start": 56, "end": 67, "label": "SECTION", "text": "Section 302"},
                    {"start": 71, "end": 74, "label": "STATUTE", "text": "IPC"},
                ]),
                "review_status": "CORRECTED_SPANS",
            }
        ]
        dataset = LegalNERDataset(verified_records, self.tokenizer, strict_verified_only=True)
        self.assertEqual(len(dataset), 1)

        item = dataset[0]
        self.assertIn("input_ids", item)
        self.assertIn("attention_mask", item)
        self.assertIn("labels", item)

        input_ids = item["input_ids"]
        labels = item["labels"]
        self.assertEqual(len(input_ids), len(labels))

        # First ([CLS]) and last ([SEP]) token must have label -100
        self.assertEqual(labels[0].item(), -100)
        self.assertEqual(labels[-1].item(), -100)

        # Entity labels must be present
        valid_labels = labels[labels != -100]
        b_court_id = self.label2id["B-COURT"]
        self.assertIn(b_court_id, valid_labels.tolist())

    def test_class_weights_computation(self):
        """Tests that inverse class weights are computed without zero-division."""
        verified_records = [
            {
                "example_id": "v1",
                "text": "Section 302 of IPC.",
                "verified_entity_spans": json.dumps([
                    {"start": 0, "end": 11, "label": "SECTION", "text": "Section 302"},
                    {"start": 15, "end": 18, "label": "STATUTE", "text": "IPC"},
                ]),
                "review_status": "VERIFIED_VALID",
            }
        ]
        dataset = LegalNERDataset(verified_records, self.tokenizer, strict_verified_only=True)
        weights = dataset.compute_class_weights()
        self.assertEqual(len(weights), len(self.label2id))
        self.assertTrue(torch.all(weights > 0))
        # Background 'O' should have lower weight than entity classes
        o_weight = weights[self.label2id["O"]].item()
        sec_weight = weights[self.label2id["B-SECTION"]].item()
        self.assertLess(o_weight, sec_weight)

    def test_entity_metrics_exact_match(self):
        """Tests CoNLL entity-level metric calculation."""
        gold = [["O", "B-COURT", "I-COURT", "O", "B-SECTION", "O"]]
        pred = [["O", "B-COURT", "I-COURT", "O", "B-SECTION", "O"]]

        metrics = compute_entity_metrics(pred, gold)
        self.assertEqual(metrics["overall_precision"], 1.0)
        self.assertEqual(metrics["overall_recall"], 1.0)
        self.assertEqual(metrics["overall_f1"], 1.0)
        self.assertEqual(metrics["true_positives"], 2)

    def test_entity_metrics_boundary_mismatch(self):
        """Tests that boundary errors are penalized in strict entity evaluation."""
        gold = [["O", "B-COURT", "I-COURT", "O"]]
        # Predicts only first token of court
        pred = [["O", "B-COURT", "O", "O"]]

        metrics = compute_entity_metrics(pred, gold)
        self.assertEqual(metrics["true_positives"], 0)
        self.assertEqual(metrics["overall_f1"], 0.0)

    def test_heuristic_baseline_model(self):
        """Tests that heuristic baseline produces valid BIO predictions."""
        baseline = HeuristicLegalNERBaseline(self.tokenizer)
        text = "Under Section 302 of the IPC, bail was denied in 2023 INSC 1004."
        bio_tags = baseline.predict_bio_tags(text)
        self.assertIn("B-SECTION", bio_tags)
        self.assertIn("B-STATUTE", bio_tags)
        self.assertIn("B-CASE_CITATION", bio_tags)


if __name__ == "__main__":
    unittest.main()

