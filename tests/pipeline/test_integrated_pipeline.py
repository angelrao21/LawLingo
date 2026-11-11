"""
Unit and Integration Tests for the LawLingo Integrated Legal Intelligence Pipeline.

Verifies:
1. LegalNER inference service extraction, offsets, and confidence scores.
2. Rhetorical Role inference service classification, confidence, and 7-class probability distributions.
3. Citation extraction and normalization preservation.
4. Document IDs, metadata, and paragraph offset traceability.
5. Error handling and resilience on empty/malformed text.
"""

import os
import sys
import unittest
from typing import Dict, Any

sys.path.insert(0, os.path.abspath("."))
from src.pipeline import (
    LawLingoPipeline,
    LegalNERInferenceService,
    RhetoricalRoleInferenceService,
    split_judgment_into_paragraphs,
)
from src.models.rhetorical.metrics import CANONICAL_ROLES


class TestIntegratedPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pipeline = LawLingoPipeline(
            ner_model_path="models/legal_ner_inlegalbert/best_tuned_checkpoint",
            rhetorical_model_path="models/rhetorical_roles_inlegalbert/best_tuned_checkpoint",
            auto_load_models=True,
        )

    def test_paragraph_segmentation_offsets(self):
        """Tests that paragraph segmentation preserves exact global character offsets."""
        text = "First paragraph of the legal judgment.\n\nSecond paragraph discusses Section 302."
        paras = split_judgment_into_paragraphs(text)

        self.assertEqual(len(paras), 2)
        for p in paras:
            extracted = text[p["char_start"]:p["char_end"]]
            self.assertEqual(extracted, p["text"])

        # Test empty string
        self.assertEqual(split_judgment_into_paragraphs(""), [])

    def test_legal_ner_inference_service(self):
        """Tests that LegalNER service extracts entities with valid offsets and confidence."""
        text = "The Supreme Court of India delivered judgment on 15 March 2024."
        ner_service = self.pipeline.ner_service
        self.assertIsNotNone(ner_service)

        entities = ner_service.extract_entities(text, source_reference="test_ref")
        self.assertIsInstance(entities, list)

        for ent in entities:
            self.assertIn("label", ent)
            self.assertIn("text", ent)
            self.assertIn("start_char", ent)
            self.assertIn("end_char", ent)
            self.assertIn("confidence", ent)
            self.assertEqual(ent["source"], "test_ref")

            # Offset sanity
            self.assertGreaterEqual(ent["start_char"], 0)
            self.assertLessEqual(ent["end_char"], len(text))
            self.assertEqual(text[ent["start_char"]:ent["end_char"]], ent["text"])
            self.assertGreaterEqual(ent["confidence"], 0.0)
            self.assertLessEqual(ent["confidence"], 1.0)

    def test_rhetorical_role_inference_service(self):
        """Tests that Rhetorical Role service classifies paragraphs with valid distribution and confidence."""
        para_text = "The criminal appeal is allowed and conviction is set aside."
        rr_service = self.pipeline.rhetorical_service
        self.assertIsNotNone(rr_service)

        res = rr_service.classify_paragraph(para_text, paragraph_index=3, source_reference="doc_01")
        self.assertIn("primary_role", res)
        self.assertIn(res["primary_role"], CANONICAL_ROLES)
        self.assertEqual(res["paragraph_index"], 3)
        self.assertEqual(res["source"], "doc_01")

        self.assertGreaterEqual(res["confidence"], 0.0)
        self.assertLessEqual(res["confidence"], 1.0)

        # Distribution should have all 7 canonical roles summing to ~1.0
        dist = res["role_distribution"]
        self.assertEqual(set(dist.keys()), set(CANONICAL_ROLES))
        self.assertAlmostEqual(sum(dist.values()), 1.0, places=2)

    def test_end_to_end_pipeline_analysis(self):
        """Tests end-to-end analysis on realistic legal judgment text."""
        judgment_text = (
            "CRIMINAL APPELLATE JURISDICTION: Criminal Appeal No. 512 of 2021.\n\n"
            "The prosecution alleged that the accused committed offences under Section 302 of the Indian Penal Code.\n\n"
            "Learned Senior Counsel for the appellant argued that FIR was delayed.\n\n"
            "Held: In view of the above findings, the criminal appeal is allowed."
        )

        metadata = {"year": 2024, "bench": "Division Bench"}
        res = self.pipeline.analyze_text(
            text=judgment_text,
            document_id="2024_INSC_512",
            metadata=metadata,
        )

        self.assertEqual(res["document_id"], "2024_INSC_512")
        self.assertEqual(res["metadata"]["year"], 2024)
        self.assertEqual(res["total_paragraphs"], 4)

        # Citations must be detected and normalized
        citations = res["citations"]
        self.assertGreaterEqual(len(citations), 1)
        normalized_cits = [c["normalized_text"] for c in citations]
        self.assertTrue(any("Section 302" in nc or "Indian Penal Code" in nc for nc in normalized_cits))

        # Check hybrid synthesized entities
        entities = res["entities"]
        self.assertGreaterEqual(len(entities), 1)
        for ent in entities:
            self.assertIn("confidence", ent)
            self.assertIn("source", ent)
            self.assertIn("start_char", ent)
            self.assertIn("end_char", ent)

        # Check paragraph-level structure
        for p in res["paragraphs"]:
            self.assertIn("primary_role", p["rhetorical_role"])
            self.assertIn("confidence", p["rhetorical_role"])
            self.assertIn("distribution", p["rhetorical_role"])

        self.assertGreater(res["processing_time_ms"], 0.0)

    def test_pipeline_error_handling_empty_and_whitespace(self):
        """Verifies pipeline handles empty or whitespace input without crashing."""
        res_empty = self.pipeline.analyze_text("", document_id="empty_doc")
        self.assertEqual(res_empty["total_paragraphs"], 0)
        self.assertEqual(res_empty["entities"], [])
        self.assertEqual(res_empty["citations"], [])

        res_spaces = self.pipeline.analyze_text("    \n\n   ", document_id="spaces_doc")
        self.assertEqual(res_spaces["total_paragraphs"], 0)

        # Test None input
        res_none = self.pipeline.analyze_text(None, document_id="none_doc")
        self.assertEqual(res_none["total_paragraphs"], 0)


if __name__ == "__main__":
    unittest.main()

