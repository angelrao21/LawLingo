"""
tests/intelligence/test_rhetorical_intelligence.py - Unit tests for Rhetorical Intelligence Module.
"""

import unittest
from src.intelligence.rhetorical_intelligence import RhetoricalIntelligenceModule, STANDARD_ROLES


class TestRhetoricalIntelligence(unittest.TestCase):
    def setUp(self):
        # Initialize without auto-loading heavy neural models for fast unit tests
        self.module = RhetoricalIntelligenceModule(auto_load=False)

    def test_organize_judgment_discourse_structure(self):
        text = """
Paragraph 1: The appellant filed a criminal appeal challenging the order of the High Court.

Paragraph 2: The point for determination is whether transit anticipatory bail can be granted.

Paragraph 3: Having considered the rival submissions and precedent, we are of the view that the appeal succeeds.
"""
        res = self.module.organize_judgment_discourse(text, document_key="TEST_CASE")

        self.assertEqual(res["document_key"], "TEST_CASE")
        self.assertEqual(res["total_paragraphs"], 3)
        self.assertEqual(len(res["paragraphs"]), 3)

        # Check standard role categories present in discourse_sections
        for role in STANDARD_ROLES:
            self.assertIn(role, res["discourse_sections"])

        # Check verification metadata
        p0 = res["paragraphs"][0]
        self.assertIn("verification_metadata", p0)
        self.assertFalse(p0["verification_metadata"]["is_legally_verified"])
        self.assertEqual(p0["verification_metadata"]["status"], "UNVERIFIED_MODEL_PREDICTION")

    def test_filter_paragraphs_by_role(self):
        paras = [
            {"paragraph_index": 0, "primary_role": "FACTS", "confidence": 0.85},
            {"paragraph_index": 1, "primary_role": "ISSUES", "confidence": 0.90},
            {"paragraph_index": 2, "primary_role": "REASONING", "confidence": 0.95},
            {"paragraph_index": 3, "primary_role": "DECISION", "confidence": 0.99},
        ]
        filtered = self.module.filter_paragraphs_by_role(paras, target_roles=["REASONING", "DECISION"])
        self.assertEqual(len(filtered), 2)
        roles = [p["primary_role"] for p in filtered]
        self.assertIn("REASONING", roles)
        self.assertIn("DECISION", roles)


if __name__ == "__main__":
    unittest.main()

