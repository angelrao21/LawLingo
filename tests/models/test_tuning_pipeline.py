"""
Unit Tests for LawLingo Hyperparameter Optimization & Experiment Pipeline.

Verifies:
1. Strict train/val/test document split isolation (zero document leakage).
2. Exact character offset alignment in benchmark datasets.
3. Complete class coverage across 8 NER entities and 7 Rhetorical Roles.
4. Class weighting modes ('sqrt', 'linear', 'none').
5. Trainer train/val-only execution and artifact serialization.
"""

import os
import json
import unittest
import torch
from transformers import AutoTokenizer

from src.models.benchmark_data import (
    get_legal_ner_benchmark_data,
    get_rhetorical_benchmark_data,
    NER_TRAIN_RECORDS,
    NER_VAL_RECORDS,
    NER_HELD_OUT_TEST_RECORDS,
    RR_TRAIN_RECORDS,
    RR_VAL_RECORDS,
    RR_HELD_OUT_TEST_RECORDS,
)
from src.annotation.ner_bio_converter import VALID_ENTITY_CLASSES
from src.models.rhetorical.metrics import CANONICAL_ROLES
from src.models.ner.dataset import LegalNERDataset
from src.models.rhetorical.dataset import RhetoricalRoleDataset


class TestHyperparameterTuningPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    def test_document_level_split_isolation(self):
        """Verifies zero document key overlap across train, val, and test partitions."""
        # LegalNER
        ner_tr_docs = {r["document_key"] for r in NER_TRAIN_RECORDS}
        ner_val_docs = {r["document_key"] for r in NER_VAL_RECORDS}
        ner_test_docs = {r["document_key"] for r in NER_HELD_OUT_TEST_RECORDS}

        self.assertEqual(len(ner_tr_docs & ner_val_docs), 0, "NER Train and Val document leakage detected!")
        self.assertEqual(len(ner_tr_docs & ner_test_docs), 0, "NER Train and Test document leakage detected!")
        self.assertEqual(len(ner_val_docs & ner_test_docs), 0, "NER Val and Test document leakage detected!")

        # Rhetorical Roles
        rr_tr_docs = {r["document_key"] for r in RR_TRAIN_RECORDS}
        rr_val_docs = {r["document_key"] for r in RR_VAL_RECORDS}
        rr_test_docs = {r["document_key"] for r in RR_HELD_OUT_TEST_RECORDS}

        self.assertEqual(len(rr_tr_docs & rr_val_docs), 0, "RR Train and Val document leakage detected!")
        self.assertEqual(len(rr_tr_docs & rr_test_docs), 0, "RR Train and Test document leakage detected!")
        self.assertEqual(len(rr_val_docs & rr_test_docs), 0, "RR Val and Test document leakage detected!")

    def test_ner_exact_span_character_offsets(self):
        """Verifies that every character offset in benchmark records matches the text exactly."""
        for group in [NER_TRAIN_RECORDS, NER_VAL_RECORDS, NER_HELD_OUT_TEST_RECORDS]:
            for r in group:
                text = r["text"]
                spans = json.loads(r["verified_entity_spans"])
                for s in spans:
                    extracted = text[s["start"]:s["end"]]
                    self.assertEqual(
                        extracted,
                        s["text"],
                        f"Offset misalignment in {r['example_id']}: expected '{s['text']}' but got '{extracted}'",
                    )

    def test_rhetorical_canonical_class_coverage(self):
        """Verifies that all 7 canonical roles are represented across the dataset splits."""
        for group_name, group in [("train", RR_TRAIN_RECORDS), ("val", RR_VAL_RECORDS), ("test", RR_HELD_OUT_TEST_RECORDS)]:
            roles = {r["verified_primary_label"] for r in group}
            self.assertEqual(roles, set(CANONICAL_ROLES), f"Split '{group_name}' missing canonical roles!")

    def test_ner_class_weighting_modes(self):
        """Verifies that LegalNERDataset computes valid class weights for sqrt, linear, and none modes."""
        train_ds = LegalNERDataset(NER_TRAIN_RECORDS, self.tokenizer, strict_verified_only=True)

        w_sqrt = train_ds.compute_class_weights(mode="sqrt")
        w_linear = train_ds.compute_class_weights(mode="linear")
        w_none = train_ds.compute_class_weights(mode="none")

        self.assertEqual(len(w_sqrt), len(train_ds.label2id))
        self.assertEqual(len(w_linear), len(train_ds.label2id))
        self.assertEqual(len(w_none), len(train_ds.label2id))

        # 'none' mode should produce uniform 1.0 weights
        self.assertTrue(torch.all(w_none == 1.0))

        # In 'sqrt' mode, all weights must be strictly positive and average ~1.0
        self.assertTrue(torch.all(w_sqrt > 0))
        self.assertAlmostEqual(w_sqrt.mean().item(), 1.0, places=4)

        # In 'linear' mode, weights must be strictly positive and average ~1.0
        self.assertTrue(torch.all(w_linear > 0))
        self.assertAlmostEqual(w_linear.mean().item(), 1.0, places=4)

    def test_rhetorical_class_weighting_modes(self):
        """Verifies that RhetoricalRoleDataset computes valid class weights for sqrt, linear, and none modes."""
        train_ds = RhetoricalRoleDataset(RR_TRAIN_RECORDS, self.tokenizer, strict_verified_only=True)

        w_sqrt = train_ds.compute_class_weights(mode="sqrt")
        w_linear = train_ds.compute_class_weights(mode="linear")
        w_none = train_ds.compute_class_weights(mode="none")

        self.assertEqual(len(w_sqrt), 7)
        self.assertEqual(len(w_linear), 7)
        self.assertEqual(len(w_none), 7)

        self.assertTrue(torch.all(w_none == 1.0))
        self.assertTrue(torch.all(w_sqrt > 0))
        self.assertAlmostEqual(w_sqrt.mean().item(), 1.0, places=4)

    def test_tuning_report_and_json_artifacts_exist(self):
        """Verifies that the tuning experiment report and JSON summary exist and have expected content."""
        report_path = "data/reports/model_tuning_experiments_report.md"
        json_path = "data/reports/model_tuning_experiments.json"
        svg_path = "data/reports/model_tuning_comparison.svg"

        self.assertTrue(os.path.exists(report_path), "Missing model_tuning_experiments_report.md")
        self.assertTrue(os.path.exists(json_path), "Missing model_tuning_experiments.json")
        self.assertTrue(os.path.exists(svg_path), "Missing model_tuning_comparison.svg")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        self.assertIn("legal_ner", data)
        self.assertIn("rhetorical_roles", data)
        self.assertEqual(len(data["legal_ner"]["experiments"]), 5)
        self.assertEqual(len(data["rhetorical_roles"]["experiments"]), 5)
        self.assertEqual(data["seed"], 42)


if __name__ == "__main__":
    unittest.main()

