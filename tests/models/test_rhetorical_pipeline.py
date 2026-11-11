"""
Unit tests for the LawLingo Rhetorical Role Classification pipeline.

Tests cover:
  1. Prerequisite enforcement — UNKNOWN/provisional records raise PrerequisiteError
  2. Verified dataset tensor shapes (padded input_ids, attention_mask, label)
  3. Class weight computation (positive, imbalanced class gets higher weight)
  4. Sequence metrics — perfect predictions → accuracy=1.0, macro_f1=1.0
  5. Sequence metrics — mixed predictions → correct per-class breakdown
  6. Confusion matrix population and structure
  7. Baseline predict DECISION for "Held: ... appeal allowed"
  8. Baseline predict PROCEDURAL for paragraph 0 with coram/appearances markers

Run from project root:
    python3 -m unittest tests/models/test_rhetorical_pipeline.py -v
"""

import sys
import os
import unittest
import torch

# Ensure project root is on the path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from src.models.rhetorical.dataset import RhetoricalRoleDataset, PrerequisiteError
from src.models.rhetorical.metrics import (
    CANONICAL_ROLES,
    ROLE2ID,
    ID2ROLE,
    compute_sequence_metrics,
)
from src.models.rhetorical.baseline import PositionHeuristicRhetoricalBaseline


# ---------------------------------------------------------------------------
# Minimal stub tokenizer — mirrors the fast-tokenizer interface without any
# network / model download.
# ---------------------------------------------------------------------------
class _StubTokenizer:
    """Deterministic stub that produces fixed-length tensors for any input text."""

    def __call__(
        self,
        text: str,
        max_length: int = 512,
        padding: str = "max_length",
        truncation: bool = True,
        return_tensors: str = "pt",
    ):
        vocab_size = 30_522  # matches BERT vocab
        seq_len = max_length if padding == "max_length" else min(len(text.split()) + 2, max_length)
        token_count = min(len(text.split()) + 2, max_length)  # [CLS] tokens [SEP]

        input_ids = torch.zeros(1, max_length, dtype=torch.long)
        input_ids[0, :token_count] = torch.randint(100, vocab_size, (token_count,))

        attention_mask = torch.zeros(1, max_length, dtype=torch.long)
        attention_mask[0, :token_count] = 1

        return {"input_ids": input_ids, "attention_mask": attention_mask}


# ---------------------------------------------------------------------------
# Shared fixture builders
# ---------------------------------------------------------------------------

def _make_unverified_records():
    """Returns records that must be rejected: provisional and UNKNOWN statuses."""
    return [
        {
            "example_id": "r1",
            "text": "The facts are as follows.",
            "suggested_label": "FACTS",
            "review_status": "PENDING_REVIEW",
            "verified_primary_label": "",
            "split": "train",
        },
        {
            "example_id": "r2",
            "text": "Court convened on 12 March.",
            "suggested_label": "UNKNOWN",
            "review_status": "UNREVIEWED",
            "verified_primary_label": "UNKNOWN",
            "split": "train",
        },
        {
            "example_id": "r3",
            "text": "Accordingly the appeal is dismissed.",
            "suggested_label": "DECISION",
            "review_status": "PROVISIONAL_STRUCTURAL",
            "verified_primary_label": "DECISION",
            "split": "train",
        },
    ]


def _make_verified_records(roles=None):
    """Returns records with verified status for each supplied role."""
    if roles is None:
        roles = CANONICAL_ROLES

    records = []
    for i, role in enumerate(roles):
        records.append({
            "example_id": f"v_{i}",
            "text": f"This is a verified paragraph for the {role} class.",
            "suggested_label": role,
            "review_status": "VERIFIED_VALID",
            "verified_primary_label": role,
            "split": "train",
        })
    return records


# ===========================================================================
# Test Suite
# ===========================================================================

class TestPrerequisiteEnforcement(unittest.TestCase):
    """Prerequisite: UNKNOWN/provisional records must raise PrerequisiteError."""

    def test_unknown_records_raise_prerequisite_error(self):
        """All unverified statuses → PrerequisiteError when strict=True."""
        records = _make_unverified_records()
        tokenizer = _StubTokenizer()
        with self.assertRaises(PrerequisiteError) as ctx:
            RhetoricalRoleDataset(
                records=records,
                tokenizer=tokenizer,
                strict_verified_only=True,
            )
        self.assertIn("PREREQUISITE CHECK FAILED", str(ctx.exception))

    def test_provisional_structural_label_rejected(self):
        """PROVISIONAL_STRUCTURAL status must not count as verified."""
        records = [
            {
                "example_id": "prov_1",
                "text": "Held: The appeal is allowed.",
                "suggested_label": "DECISION",
                "review_status": "PROVISIONAL_STRUCTURAL",
                "verified_primary_label": "DECISION",
                "split": "train",
            }
        ]
        tokenizer = _StubTokenizer()
        with self.assertRaises(PrerequisiteError):
            RhetoricalRoleDataset(
                records=records,
                tokenizer=tokenizer,
                strict_verified_only=True,
            )

    def test_verified_record_passes_prerequisite(self):
        """A single VERIFIED_VALID record must not raise PrerequisiteError."""
        records = _make_verified_records(roles=["FACTS"])
        tokenizer = _StubTokenizer()
        # Must not raise
        dataset = RhetoricalRoleDataset(
            records=records,
            tokenizer=tokenizer,
            strict_verified_only=True,
        )
        self.assertEqual(len(dataset), 1)

    def test_mixed_batch_uses_only_verified(self):
        """Mix of verified + unverified → only verified rows appear in dataset."""
        unverified = _make_unverified_records()
        verified = _make_verified_records(roles=["REASONING", "DECISION"])
        records = unverified + verified
        tokenizer = _StubTokenizer()
        dataset = RhetoricalRoleDataset(
            records=records,
            tokenizer=tokenizer,
            strict_verified_only=True,
        )
        self.assertEqual(len(dataset), 2)

    def test_unknown_primary_label_excluded_even_if_status_verified(self):
        """verified_primary_label='UNKNOWN' is never a valid training class."""
        records = [
            {
                "example_id": "unk_verified",
                "text": "Unknown paragraph.",
                "suggested_label": "UNKNOWN",
                "review_status": "VERIFIED_VALID",    # status is 'verified' but label is UNKNOWN
                "verified_primary_label": "UNKNOWN",  # UNKNOWN not in ROLE2ID
                "split": "train",
            }
        ]
        tokenizer = _StubTokenizer()
        with self.assertRaises(PrerequisiteError):
            RhetoricalRoleDataset(
                records=records,
                tokenizer=tokenizer,
                strict_verified_only=True,
            )


class TestVerifiedDatasetTensorShapes(unittest.TestCase):
    """Verify that tokenized tensors have the expected shapes and dtypes."""

    def setUp(self):
        self.tokenizer = _StubTokenizer()
        self.max_length = 128
        records = _make_verified_records()  # one per class = 7
        self.dataset = RhetoricalRoleDataset(
            records=records,
            tokenizer=self.tokenizer,
            max_length=self.max_length,
            strict_verified_only=True,
        )

    def test_dataset_length_matches_verified_records(self):
        self.assertEqual(len(self.dataset), len(CANONICAL_ROLES))

    def test_input_ids_shape(self):
        item = self.dataset[0]
        self.assertEqual(item["input_ids"].shape, torch.Size([self.max_length]))
        self.assertEqual(item["input_ids"].dtype, torch.long)

    def test_attention_mask_shape(self):
        item = self.dataset[0]
        self.assertEqual(item["attention_mask"].shape, torch.Size([self.max_length]))
        self.assertEqual(item["attention_mask"].dtype, torch.long)

    def test_label_is_scalar_long(self):
        for i in range(len(self.dataset)):
            item = self.dataset[i]
            self.assertEqual(item["label"].shape, torch.Size([]))
            self.assertEqual(item["label"].dtype, torch.long)

    def test_label_values_in_valid_range(self):
        for i in range(len(self.dataset)):
            lbl = self.dataset[i]["label"].item()
            self.assertIn(lbl, ROLE2ID.values(), f"Label ID {lbl} is out of expected range")

    def test_label_ids_cover_all_canonical_roles(self):
        """One record per class → all 7 label IDs must appear in the dataset."""
        label_ids = {self.dataset[i]["label"].item() for i in range(len(self.dataset))}
        expected_ids = set(ROLE2ID.values())
        self.assertEqual(label_ids, expected_ids)

    def test_attention_mask_binary(self):
        """attention_mask entries must be 0 or 1."""
        for i in range(len(self.dataset)):
            mask = self.dataset[i]["attention_mask"]
            unique_vals = mask.unique().tolist()
            for v in unique_vals:
                self.assertIn(v, [0, 1])

    def test_metadata_fields_present(self):
        item = self.dataset[0]
        for key in ("example_id", "text", "gold_role"):
            self.assertIn(key, item, f"Expected metadata key '{key}' missing from item")


class TestClassWeightsComputation(unittest.TestCase):
    """Class weights must be positive; minority class gets higher weight."""

    def test_all_weights_positive(self):
        records = _make_verified_records()  # one per class — balanced
        dataset = RhetoricalRoleDataset(
            records=records,
            tokenizer=_StubTokenizer(),
            strict_verified_only=True,
        )
        weights = dataset.compute_class_weights()
        self.assertEqual(weights.shape, torch.Size([len(CANONICAL_ROLES)]))
        for i, w in enumerate(weights.tolist()):
            self.assertGreater(w, 0.0, f"Weight for class {i} must be positive")

    def test_minority_class_gets_higher_weight(self):
        """If DECISION has fewer samples, its weight should be >= FACTS weight."""
        # 4 FACTS, 1 DECISION
        records = (
            _make_verified_records(roles=["FACTS"] * 4)
            + _make_verified_records(roles=["DECISION"])
        )
        # Assign unique example_ids
        for i, r in enumerate(records):
            r["example_id"] = f"cw_{i}"

        dataset = RhetoricalRoleDataset(
            records=records,
            tokenizer=_StubTokenizer(),
            strict_verified_only=True,
        )
        weights = dataset.compute_class_weights()
        facts_id = ROLE2ID["FACTS"]
        decision_id = ROLE2ID["DECISION"]
        self.assertGreaterEqual(
            weights[decision_id].item(),
            weights[facts_id].item(),
            "Minority class DECISION should have weight >= majority class FACTS",
        )

    def test_balanced_weights_are_approximately_equal(self):
        """With exactly one sample per class the weights should be approximately equal."""
        records = _make_verified_records()  # 7 records, 1 per class
        dataset = RhetoricalRoleDataset(
            records=records,
            tokenizer=_StubTokenizer(),
            strict_verified_only=True,
        )
        weights = dataset.compute_class_weights()
        w_list = weights.tolist()
        mean_w = sum(w_list) / len(w_list)
        for w in w_list:
            self.assertAlmostEqual(w, mean_w, delta=0.1,
                                   msg="Balanced dataset → weights should be approximately equal")


class TestSequenceMetricsPerfect(unittest.TestCase):
    """Perfect predictions → accuracy=1.0, macro_f1=1.0, weighted_f1=1.0."""

    def setUp(self):
        self.refs = CANONICAL_ROLES  # one sample per class
        self.preds = CANONICAL_ROLES  # identical → all correct

    def test_perfect_accuracy(self):
        result = compute_sequence_metrics(self.preds, self.refs)
        self.assertAlmostEqual(result["accuracy"], 1.0, places=4)

    def test_perfect_macro_f1(self):
        result = compute_sequence_metrics(self.preds, self.refs)
        self.assertAlmostEqual(result["macro_f1"], 1.0, places=4)

    def test_perfect_weighted_f1(self):
        result = compute_sequence_metrics(self.preds, self.refs)
        self.assertAlmostEqual(result["weighted_f1"], 1.0, places=4)

    def test_correct_predictions_count(self):
        result = compute_sequence_metrics(self.preds, self.refs)
        self.assertEqual(result["correct_predictions"], len(CANONICAL_ROLES))

    def test_total_samples(self):
        result = compute_sequence_metrics(self.preds, self.refs)
        self.assertEqual(result["total_samples"], len(CANONICAL_ROLES))


class TestSequenceMetricsMixed(unittest.TestCase):
    """Mixed predictions → per-class breakdown must be correct."""

    def setUp(self):
        # FACTS×3 correct, ISSUES×2 correct, ARGUMENTS×1 mis-labelled as FACTS
        self.refs  = ["FACTS", "FACTS", "FACTS", "ISSUES", "ISSUES", "ARGUMENTS"]
        self.preds = ["FACTS", "FACTS", "FACTS", "ISSUES", "ISSUES", "FACTS"]  # last is wrong
        self.result = compute_sequence_metrics(self.preds, self.refs)

    def test_accuracy(self):
        # 5 correct out of 6
        self.assertAlmostEqual(self.result["accuracy"], 5 / 6, places=4)

    def test_facts_precision(self):
        # FACTS predicted 4 times (3 TP + 1 FP), TP=3 → precision = 3/4
        facts = self.result["per_class"]["FACTS"]
        self.assertAlmostEqual(facts["precision"], 0.75, places=4)

    def test_facts_recall(self):
        # FACTS gold = 3, all 3 recalled → recall = 1.0
        facts = self.result["per_class"]["FACTS"]
        self.assertAlmostEqual(facts["recall"], 1.0, places=4)

    def test_arguments_recall(self):
        # ARGUMENTS gold = 1, predicted as FACTS → recall = 0.0
        args = self.result["per_class"]["ARGUMENTS"]
        self.assertAlmostEqual(args["recall"], 0.0, places=4)

    def test_per_class_keys_present(self):
        for role in CANONICAL_ROLES:
            self.assertIn(role, self.result["per_class"])

    def test_per_class_metrics_have_required_keys(self):
        for role in CANONICAL_ROLES:
            metric = self.result["per_class"][role]
            for key in ("precision", "recall", "f1", "support"):
                self.assertIn(key, metric, f"Key '{key}' missing for class {role}")

    def test_macro_f1_is_mean_of_per_class_f1(self):
        per_class_f1s = [v["f1"] for v in self.result["per_class"].values()]
        expected_macro = sum(per_class_f1s) / len(per_class_f1s)
        self.assertAlmostEqual(self.result["macro_f1"], round(expected_macro, 4), places=3)

    def test_empty_predictions_returns_zero_metrics(self):
        result = compute_sequence_metrics([], [])
        self.assertEqual(result["accuracy"], 0.0)
        self.assertEqual(result["macro_f1"], 0.0)
        self.assertEqual(result["weighted_f1"], 0.0)


class TestConfusionMatrix(unittest.TestCase):
    """Confusion matrix must be populated correctly."""

    def setUp(self):
        # One of each class correct, one FACTS mis-labelled as REASONING
        self.refs  = ["FACTS", "ISSUES", "ARGUMENTS", "EVIDENCE", "REASONING", "DECISION", "PROCEDURAL", "FACTS"]
        self.preds = ["FACTS", "ISSUES", "ARGUMENTS", "EVIDENCE", "REASONING", "DECISION", "PROCEDURAL", "REASONING"]
        self.result = compute_sequence_metrics(self.preds, self.refs)

    def test_confusion_matrix_has_all_classes(self):
        cm = self.result["confusion_matrix"]
        for role in CANONICAL_ROLES:
            self.assertIn(role, cm, f"Row '{role}' missing from confusion matrix")
            for pred_role in CANONICAL_ROLES:
                self.assertIn(pred_role, cm[role],
                              f"Column '{pred_role}' missing from confusion matrix row '{role}'")

    def test_correct_diagonal_entries(self):
        cm = self.result["confusion_matrix"]
        for role in CANONICAL_ROLES:
            if role == "FACTS":
                # One TP, one error → diagonal should be 1
                self.assertEqual(cm["FACTS"]["FACTS"], 1)
            else:
                self.assertEqual(cm[role][role], 1)

    def test_off_diagonal_entry_for_misclassification(self):
        cm = self.result["confusion_matrix"]
        # FACTS → REASONING = 1
        self.assertEqual(cm["FACTS"]["REASONING"], 1)

    def test_confusion_matrix_row_sums_equal_support(self):
        from collections import Counter
        cm = self.result["confusion_matrix"]
        gold_counts = Counter(self.refs)
        for role in CANONICAL_ROLES:
            row_sum = sum(cm[role].values())
            self.assertEqual(row_sum, gold_counts[role],
                             f"Row sum for '{role}' should equal its support count")


class TestBaselineModelPredict(unittest.TestCase):
    """Deterministic baseline must return expected role labels."""

    def setUp(self):
        self.baseline = PositionHeuristicRhetoricalBaseline()

    # ---- DECISION -----------------------------------------------------------

    def test_predict_decision_held(self):
        text = "Held: In the result, the appeal is accordingly allowed."
        pred = self.baseline.predict_role(text, position=5)
        self.assertEqual(pred, "DECISION")

    def test_predict_decision_appeal_allowed(self):
        text = "In the result, the appeal is accordingly allowed with no order as to costs."
        pred = self.baseline.predict_role(text, position=4)
        self.assertEqual(pred, "DECISION")

    def test_predict_decision_appeal_dismissed(self):
        text = "The appeal is dismissed. No order as to costs."
        pred = self.baseline.predict_role(text, position=6)
        self.assertEqual(pred, "DECISION")

    def test_predict_decision_conviction_set_aside(self):
        text = "Conviction is set aside. The accused is acquitted."
        pred = self.baseline.predict_role(text, position=7)
        self.assertEqual(pred, "DECISION")

    # ---- PROCEDURAL ---------------------------------------------------------

    def test_predict_procedural_appearances(self):
        text = "Appearances: Mr. Sharma for Appellant; Ms. Roy for Respondent."
        pred = self.baseline.predict_role(text, position=0)
        self.assertEqual(pred, "PROCEDURAL")

    def test_predict_procedural_civil_appellate_jurisdiction(self):
        text = "IN THE SUPREME COURT OF INDIA CIVIL APPELLATE JURISDICTION Civil Appeal No. 1234/2024"
        pred = self.baseline.predict_role(text, position=0)
        self.assertEqual(pred, "PROCEDURAL")

    def test_predict_procedural_criminal_appellate_jurisdiction(self):
        text = "IN THE SUPREME COURT OF INDIA CRIMINAL APPELLATE JURISDICTION Criminal Appeal No. 456/2024"
        pred = self.baseline.predict_role(text, position=1)
        self.assertEqual(pred, "PROCEDURAL")

    def test_predict_procedural_coram_position_zero(self):
        # Baseline checks for "jj.]" (bench marker) or "c.j.i.]" at position 0.
        text = "BEFORE: HON'BLE THE CHIEF JUSTICE [C.J.I.] AND HON'BLE MR. JUSTICE XYZ [JJ.]"
        pred = self.baseline.predict_role(text, position=0)
        self.assertEqual(pred, "PROCEDURAL")

    # ---- ISSUES -------------------------------------------------------------

    def test_predict_issues_keyword(self):
        text = "The question that arises for consideration is whether the accused was afforded a fair hearing."
        pred = self.baseline.predict_role(text, position=3)
        self.assertEqual(pred, "ISSUES")

    def test_predict_issues_issue_for_consideration(self):
        text = "Issue for consideration: Whether the High Court was right to allow the writ petition."
        pred = self.baseline.predict_role(text, position=2)
        self.assertEqual(pred, "ISSUES")

    # ---- ARGUMENTS ----------------------------------------------------------

    def test_predict_arguments_senior_counsel(self):
        text = "Learned Senior Counsel argued that the impugned order suffers from manifest arbitrariness."
        pred = self.baseline.predict_role(text, position=3)
        self.assertEqual(pred, "ARGUMENTS")

    def test_predict_arguments_it_was_contended(self):
        text = "It was contended by the respondent that the lower court erred in its appreciation of evidence."
        pred = self.baseline.predict_role(text, position=4)
        self.assertEqual(pred, "ARGUMENTS")

    # ---- EVIDENCE -----------------------------------------------------------

    def test_predict_evidence_pw_marker(self):
        text = "PW-3, the eye-witness, stated in his deposition that he saw the accused at the scene."
        pred = self.baseline.predict_role(text, position=5)
        self.assertEqual(pred, "EVIDENCE")

    def test_predict_evidence_post_mortem_report(self):
        text = "The post-mortem report confirmed cause of death as asphyxia."
        pred = self.baseline.predict_role(text, position=4)
        self.assertEqual(pred, "EVIDENCE")

    # ---- Batch prediction ---------------------------------------------------

    def test_predict_batch_returns_correct_length(self):
        texts = [
            "Held: The appeal is allowed.",
            "Appearances: Mr. A for petitioner.",
            "Learned counsel argued that the order was erroneous.",
        ]
        positions = [6, 0, 3]
        preds = self.baseline.predict_batch(texts, positions)
        self.assertEqual(len(preds), 3)

    def test_predict_batch_all_in_canonical_roles(self):
        texts = [
            "The facts of the case are as follows.",
            "Issue for consideration: whether bail should be granted.",
            "PW-1 deposed that he saw the accused.",
            "Held: The appeal is allowed.",
            "Appearances: Counsel on behalf of parties.",
            "This court is of the opinion that the reasoning of the High Court is flawed.",
        ]
        positions = [1, 2, 4, 7, 0, 5]
        preds = self.baseline.predict_batch(texts, positions)
        for pred in preds:
            self.assertIn(pred, CANONICAL_ROLES, f"Predicted role '{pred}' not in CANONICAL_ROLES")

    # ---- Evaluate batch -----------------------------------------------------

    def test_evaluate_batch_returns_metrics_dict(self):
        texts = ["Held: appeal allowed.", "Appearances: counsel present."]
        positions = [5, 0]
        golds = ["DECISION", "PROCEDURAL"]
        result = self.baseline.evaluate_batch(texts, positions, golds)
        for key in ("accuracy", "macro_f1", "weighted_f1", "per_class", "confusion_matrix"):
            self.assertIn(key, result, f"Key '{key}' missing from evaluate_batch result")

    def test_evaluate_batch_perfect_predictions(self):
        texts = [
            "Held: The appeal is accordingly allowed.",
            "Appearances: Mr. Sharma for appellant.",
        ]
        positions = [5, 0]
        golds = ["DECISION", "PROCEDURAL"]
        result = self.baseline.evaluate_batch(texts, positions, golds)
        self.assertAlmostEqual(result["accuracy"], 1.0, places=4)


# ---------------------------------------------------------------------------
# Role-to-ID and ID-to-Role round-trip
# ---------------------------------------------------------------------------

class TestRoleIdMapping(unittest.TestCase):
    """ROLE2ID and ID2ROLE must form a bijection over CANONICAL_ROLES."""

    def test_role2id_covers_all_canonical_roles(self):
        for role in CANONICAL_ROLES:
            self.assertIn(role, ROLE2ID)

    def test_id2role_covers_all_ids(self):
        for i in range(len(CANONICAL_ROLES)):
            self.assertIn(i, ID2ROLE)

    def test_round_trip(self):
        for role in CANONICAL_ROLES:
            self.assertEqual(ID2ROLE[ROLE2ID[role]], role)

    def test_no_duplicate_ids(self):
        ids = list(ROLE2ID.values())
        self.assertEqual(len(ids), len(set(ids)))

    def test_unknown_not_in_role2id(self):
        self.assertNotIn("UNKNOWN", ROLE2ID)


if __name__ == "__main__":
    unittest.main(verbosity=2)
