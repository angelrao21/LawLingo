"""
tests/intelligence/test_citation_intelligence.py - Unit tests for Citation Intelligence Module.
"""

import unittest
from src.intelligence.citation_intelligence import CitationIntelligenceModule


class TestCitationIntelligence(unittest.TestCase):
    def setUp(self):
        self.module = CitationIntelligenceModule(source_lookup_path="data/processed/source_lookup.parquet")

    def test_resolve_neutral_citation_in_corpus(self):
        text = "This Court in Priya Indoria v. State (2023 INSC 1008) observed the constitutional scope of transit anticipatory bail."
        res = self.module.extract_and_resolve_citations(text, source_document_key="2024_INSC_TEST")

        self.assertGreaterEqual(res["total_case_citations"], 1)
        self.assertGreaterEqual(res["resolved_count"], 1)

        resolved = res["resolved_citations"][0]
        self.assertEqual(resolved["target_document_key"], "2023_INSC_1008")
        self.assertEqual(resolved["resolution_status"], "RESOLVED")
        self.assertTrue(resolved["is_intra_corpus"])

        # Check directed edge
        edges = res["directed_edges"]
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["source"], "2024_INSC_TEST")
        self.assertEqual(edges[0]["target"], "2023_INSC_1008")
        self.assertEqual(edges[0]["edge_type"], "CITES")

    def test_unresolved_external_precedent(self):
        text = "Relying on the landmark five-judge bench decision in Maneka Gandhi v. Union of India (1978) 1 SCC 248, personal liberty was upheld."
        res = self.module.extract_and_resolve_citations(text, source_document_key="2024_INSC_TEST")

        self.assertGreaterEqual(res["total_case_citations"], 1)
        self.assertGreaterEqual(res["unresolved_external_count"], 1)

        unresolved = res["unresolved_external_citations"][0]
        self.assertEqual(unresolved["resolution_status"], "UNRESOLVED_EXTERNAL_PRECEDENT")
        self.assertIsNone(unresolved["target_document_key"])
        self.assertFalse(unresolved["is_intra_corpus"])
        self.assertEqual(unresolved["subtype"], "SCC")

    def test_empty_text(self):
        res = self.module.extract_and_resolve_citations("", source_document_key="EMPTY_DOC")
        self.assertEqual(res["total_citations_count"], 0)
        self.assertEqual(len(res["resolved_citations"]), 0)


if __name__ == "__main__":
    unittest.main()

