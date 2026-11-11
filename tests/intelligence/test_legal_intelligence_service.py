"""
tests/intelligence/test_legal_intelligence_service.py - Integration tests for Legal Intelligence Service.
"""

import unittest
from src.intelligence.legal_intelligence_service import LegalIntelligenceService
from src.intelligence.entity_intelligence import EntityIntelligenceModule
from src.intelligence.citation_intelligence import CitationIntelligenceModule
from src.intelligence.rhetorical_intelligence import RhetoricalIntelligenceModule
from src.intelligence.case_graph import LegalCaseGraph


class TestLegalIntelligenceService(unittest.TestCase):
    def setUp(self):
        # Initialize service with auto_load=False for rapid and lightweight integration testing
        self.service = LegalIntelligenceService(auto_load=False)

    def test_load_judgment_text(self):
        text = self.service.load_judgment_text("2023_INSC_1008")
        self.assertIsNotNone(text)
        self.assertIn("PRIYA INDORIA", text)
        self.assertIn("438", text)

    def test_analyze_judgment_end_to_end(self):
        # Test on a real case snippet
        text = """
PRIYA INDORIA v. STATE OF KARNATAKA AND ORS.
The appellant approached the High Court seeking transit anticipatory bail under Section 438 of the Code of Criminal Procedure, 1973.
This Court in (2023 INSC 1007) reiterated that personal liberty under Article 21 must be preserved.
Accordingly, the appeal is allowed and interim protection is granted.
"""
        meta = {
            "case_name": "Priya Indoria v. State of Karnataka",
            "judgment_year": 2023,
            "court": "Supreme Court of India",
        }
        res = self.service.analyze_judgment(
            document_key="2023_INSC_1008",
            text=text,
            metadata=meta,
        )

        self.assertEqual(res["document_key"], "2023_INSC_1008")
        self.assertIn("rhetorical_intelligence", res)
        self.assertIn("entity_intelligence", res)
        self.assertIn("citation_intelligence", res)
        self.assertIn("graph", res)

        # Check graph population
        graph: LegalCaseGraph = res["graph"]
        self.assertIn("case:2023_INSC_1008", graph.nodes)
        self.assertIn("court:supreme_court_of_india", graph.nodes)


if __name__ == "__main__":
    unittest.main()

