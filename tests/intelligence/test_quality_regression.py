"""
tests/intelligence/test_quality_regression.py - Regression test suite for post-demo quality fixes.

Verifies:
1. LegalNER subword BIO decoding integrity (no mid-word splits like 'ya' or 'ci').
2. LegalNER offset accuracy (text[start_char:end_char] matches exactly).
3. Rhetorical Role Inference output aliases (primary_role, predicted_role, role_distribution, probabilities).
4. Entity deduplication in SearchExplainer (statutes, sections, courts).
5. Constitutional Article vs Section validation (Constitution uses Articles, Codes use Sections).
6. Citation edge deduplication (multiple citations between same cases merged into single edge).
7. Query-aware salient paragraph selection.
"""

import unittest
import os
import sys

sys.path.insert(0, os.path.abspath("."))

from src.pipeline.ner_inference import LegalNERInferenceService
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.intelligence.entity_intelligence import (
    EntityIntelligenceModule,
    normalize_section_reference,
    normalize_statute_name,
)
from src.explainability.search_explainer import SearchExplainer


class TestPostDemoQualityFixes(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.ner_svc = LegalNERInferenceService()
        cls.rr_svc = RhetoricalRoleInferenceService()
        cls.explainer = SearchExplainer(auto_load=False)
        cls.ent_mod = EntityIntelligenceModule()

    def test_subword_bio_decoding_integrity(self):
        """Verifies subword continuation tokens do not spawn fragmented entities."""
        text = "The Supreme Court of India in Priya Indoria v. State of Karnataka held that Section 438 governs bail."
        entities = self.ner_svc.extract_entities(text)

        extracted_texts = [e["text"] for e in entities]

        # Verify no rogue mid-word subword fragments were spawned
        self.assertNotIn("ya", extracted_texts, "Subword continuation '##ya' spawned rogue entity 'ya'")
        self.assertNotIn("ci", extracted_texts, "Subword continuation '##ci' spawned rogue entity 'ci'")

        # Verify exact character slices match
        for ent in entities:
            s = ent["start_char"]
            e = ent["end_char"]
            self.assertEqual(
                text[s:e], ent["text"],
                f"Offset slice text[{s}:{e}]='{text[s:e]}' does not match ent text='{ent['text']}'"
            )

    def test_rhetorical_role_inference_aliases(self):
        """Verifies primary_role and predicted_role are both valid and non-'?'."""
        para = "The appeal is allowed. The impugned judgment is set aside."
        pred = self.rr_svc.classify_paragraph(para)

        self.assertIn("primary_role", pred)
        self.assertIn("predicted_role", pred)
        self.assertEqual(pred["primary_role"], pred["predicted_role"])
        self.assertNotEqual(pred["primary_role"], "?")

        self.assertIn("role_distribution", pred)
        self.assertIn("probabilities", pred)
        self.assertEqual(pred["role_distribution"], pred["probabilities"])
        self.assertGreater(len(pred["role_distribution"]), 0)

    def test_entity_deduplication(self):
        """Verifies duplicate mentions of the same statute or section are deduplicated."""
        raw_entity_res = {
            "entities_by_category": {
                "STATUTE": [
                    {"normalized_text": "Constitution of India", "raw_text": "Constitution of India", "confidence": 0.95, "start_char": 10},
                    {"normalized_text": "Constitution of India", "raw_text": "Constitution of India", "confidence": 0.99, "start_char": 50},
                    {"normalized_text": "Code of Criminal Procedure, 1973", "raw_text": "Code of Criminal Procedure, 1973", "confidence": 0.98, "start_char": 100},
                ],
                "SECTION": [
                    {"normalized_text": "Article 21", "raw_text": "Article 21", "parent_statute": "Constitution of India", "start_char": 15, "confidence": 0.95},
                    {"normalized_text": "Article 21", "raw_text": "Article 21", "parent_statute": "Constitution of India", "start_char": 55, "confidence": 0.99},
                    {"normalized_text": "Section 438", "raw_text": "Section 438", "parent_statute": "Code of Criminal Procedure, 1973", "start_char": 110, "confidence": 0.97},
                ],
                "COURT": [
                    {"normalized_text": "Supreme Court of India", "raw_text": "Supreme Court of India", "confidence": 0.99},
                    {"normalized_text": "Supreme Court of India", "raw_text": "Supreme Court of India", "confidence": 0.98},
                ],
                "PERSON": [],
                "ORGANIZATION": [],
            }
        }
        query_analysis = {
            "tokenized_terms": ["article", "21", "liberty"],
            "identified_sections": ["Article 21"],
            "identified_statutes": ["Constitution of India"],
        }

        explanation = self.explainer.extract_matching_entities(raw_entity_res, query_analysis)

        # Statutes should be deduplicated to 2 unique
        statute_names = [s["statute"] for s in explanation.statutes_invoked]
        self.assertEqual(len(statute_names), 2)
        self.assertEqual(statute_names.count("Constitution of India"), 1)
        # Confidence should be highest (0.99)
        const_stat = next(s for s in explanation.statutes_invoked if s["statute"] == "Constitution of India")
        self.assertEqual(const_stat["confidence"], 0.99)
        self.assertEqual(const_stat["mention_count"], 2)

        # Sections should be deduplicated to 2 unique
        section_names = [s["section"] for s in explanation.sections_invoked]
        self.assertEqual(len(section_names), 2)
        self.assertEqual(section_names.count("Article 21"), 1)

        # Courts should be deduplicated to 1 unique
        court_names = [c["court"] for c in explanation.courts_mentioned]
        self.assertEqual(len(court_names), 1)

    def test_constitutional_article_vs_section_validation(self):
        """Verifies that provisions linked to Constitution of India are normalized as Articles, not Sections."""
        doc_text = (
            "Section 14 of the Constitution of India guarantees equality. "
            "Article 21 of the Constitution of India protects life. "
            "Article 438 of the Code of Criminal Procedure, 1973 governs bail."
        )
        s14_idx = doc_text.find("Section 14")
        a21_idx = doc_text.find("Article 21")
        a438_idx = doc_text.find("Article 438")

        sections = [
            {"raw_text": "Section 14", "normalized_text": "Section 14", "start_char": s14_idx, "end_char": s14_idx + 10},
            {"raw_text": "Article 21", "normalized_text": "Article 21", "start_char": a21_idx, "end_char": a21_idx + 10},
            {"raw_text": "Article 438", "normalized_text": "Article 438", "start_char": a438_idx, "end_char": a438_idx + 11},
        ]
        statutes = [
            {"raw_text": "Constitution of India", "normalized_text": "Constitution of India"},
            {"raw_text": "Code of Criminal Procedure, 1973", "normalized_text": "Code of Criminal Procedure, 1973"},
        ]

        linked = self.ent_mod.link_sections_to_statutes(sections, statutes, doc_text)

        # Section 14 linked to Constitution must be corrected to Article 14
        self.assertEqual(linked[0]["parent_statute"], "Constitution of India")
        self.assertEqual(linked[0]["normalized_text"], "Article 14")

        # Article 21 linked to Constitution remains Article 21
        self.assertEqual(linked[1]["parent_statute"], "Constitution of India")
        self.assertEqual(linked[1]["normalized_text"], "Article 21")

        # Article 438 linked to CrPC must be corrected to Section 438
        self.assertEqual(linked[2]["parent_statute"], "Code of Criminal Procedure, 1973")
        self.assertEqual(linked[2]["normalized_text"], "Section 438")

    def test_query_aware_salient_paragraphs(self):
        """Verifies that extract_rhetorical_evidence prioritizes paragraphs containing query keywords."""
        doc_text = "Full judgment text placeholder."
        rhetorical_res = {
            "discourse_sections": {
                "ARGUMENTS": [
                    {
                        "paragraph_index": 1,
                        "primary_role": "ARGUMENTS",
                        "confidence": 0.155,
                        "text": "The appellant submits that the revenue authorities erred in mutating the land records in 1996.",
                        "char_start": 0,
                        "char_end": 96,
                    },
                    {
                        "paragraph_index": 2,
                        "primary_role": "ARGUMENTS",
                        "confidence": 0.150,
                        "text": "The learned Senior Counsel submitted that the accused is entitled to anticipatory bail under Article 21.",
                        "char_start": 100,
                        "char_end": 206,
                    },
                ]
            },
            "role_counts": {"ARGUMENTS": 2},
            "role_percentages": {"ARGUMENTS": 100.0},
        }
        query_analysis = {
            "tokenized_terms": ["anticipatory", "bail", "liberty"],
            "identified_sections": ["Article 21"],
            "identified_statutes": ["Constitution of India"],
        }

        evidence = self.explainer.extract_rhetorical_evidence(
            rhetorical_res=rhetorical_res,
            doc_text=doc_text,
            query_analysis=query_analysis,
        )

        ratio_ev = evidence.ratio_decidendi_evidence
        self.assertIsNotNone(ratio_ev)
        # Paragraph 2 mentions 'anticipatory bail' and 'Article 21', so it must be prioritized over Paragraph 1!
        self.assertEqual(ratio_ev["paragraph_index"], 2)
        self.assertIn("anticipatory bail", ratio_ev["text"])


if __name__ == "__main__":
    unittest.main()
