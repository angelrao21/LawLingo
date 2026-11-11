"""
tests/explainability/test_search_explainer.py - Unit & Integration tests for Explainable Legal Search Engine.
"""

import unittest
from src.explainability.search_explainer import SearchExplainer
from src.explainability.models import (
    RetrievalComponentExplanation,
    ExplainableJudgmentResult,
    ExplainableSearchResponse,
)
from src.explainability.schema import EXPLAINABLE_SEARCH_SCHEMA


class TestSearchExplainer(unittest.TestCase):
    def setUp(self):
        # Initialize explainer with auto_load=False for rapid unit testing
        self.explainer = SearchExplainer(auto_load=False)

    def test_query_analysis(self):
        q = "anticipatory bail under Section 438 of CrPC and Article 21 personal liberty"
        analysis = self.explainer.analyze_query(q)

        self.assertIn("Section 438", analysis["identified_sections"])
        self.assertIn("Article 21", analysis["identified_sections"])
        self.assertIn("Code of Criminal Procedure, 1973", analysis["identified_statutes"])
        self.assertIn("anticipatory", analysis["tokenized_terms"])
        self.assertIn("bail", analysis["tokenized_terms"])

    def test_compute_retrieval_explanation_balanced_synergy(self):
        candidate = {
            "document_key": "2023_INSC_1008",
            "score": 0.032258,
            "bm25_rank": 2,
            "semantic_rank": 2,
            "bm25_score": 32.78,
            "semantic_score": 0.746,
        }
        query_tokens = ["anticipatory", "bail", "liberty"]
        doc_text = "This Court in Priya Indoria discusses transit anticipatory bail and personal liberty."

        res = self.explainer.compute_retrieval_explanation(
            candidate=candidate,
            query_tokens=query_tokens,
            doc_text=doc_text,
            final_rank=1,
            rrf_k=60,
        )

        self.assertEqual(res.final_rank, 1)
        self.assertEqual(res.bm25_rank, 2)
        self.assertEqual(res.semantic_rank, 2)
        # Because both ranks are 2, contribution should be exactly 50% each
        self.assertAlmostEqual(res.bm25_contribution_percent, 50.0, delta=0.5)
        self.assertAlmostEqual(res.semantic_contribution_percent, 50.0, delta=0.5)
        self.assertIn("balanced hybrid synergy", res.retrieval_justification.lower())
        self.assertIn("anticipatory", res.query_terms_matched)
        self.assertIn("bail", res.query_terms_matched)

    def test_compute_retrieval_explanation_semantic_driven(self):
        candidate = {
            "document_key": "2024_INSC_750",
            "score": 0.025,
            "bm25_rank": 40,
            "semantic_rank": 2,
        }
        res = self.explainer.compute_retrieval_explanation(
            candidate=candidate,
            query_tokens=["quashing"],
            doc_text="quashing of proceedings",
            final_rank=4,
            rrf_k=60,
        )
        self.assertGreater(res.semantic_contribution_percent, res.bm25_contribution_percent)
        self.assertIn("dense semantic retrieval", res.retrieval_justification.lower())

    def test_verify_offsets(self):
        doc_text = "Supreme Court of India delivered judgment on Section 438 CrPC."
        # Substring "Section 438" starts at index 45, ends at 56
        self.assertTrue(self.explainer.verify_offsets(doc_text, 45, 56, "Section 438"))
        # Invalid offsets
        self.assertFalse(self.explainer.verify_offsets(doc_text, 10, 15, "Section 438"))

    def test_citation_explanation_inter_result_links(self):
        citation_res = {
            "total_case_citations": 2,
            "resolved_citations": [
                {
                    "target_document_key": "2023_INSC_1007",
                    "target_case_name": "Vivek Kaisth v. State",
                    "raw_text": "2023 INSC 1007",
                    "normalized_text": "2023 INSC 1007",
                    "paragraph_index": 5,
                    "context_snippet": "as held in 2023 INSC 1007...",
                }
            ],
            "unresolved_external_citations": [
                {
                    "subtype": "SCC",
                    "raw_text": "(1978) 1 SCC 248",
                    "normalized_text": "(1978) 1 SCC 248",
                    "context_snippet": "Maneka Gandhi (1978) 1 SCC 248",
                }
            ],
            "ambiguous_citations": [],
        }

        # Suppose 2023_INSC_1007 is also among the retrieved results
        other_keys = {"2023_INSC_1007", "2024_INSC_999"}
        cit_exp = self.explainer.extract_citation_explanation(citation_res, other_keys)

        self.assertEqual(cit_exp.total_citations_count, 2)
        self.assertEqual(cit_exp.resolved_intra_corpus_count, 1)
        self.assertEqual(cit_exp.external_precedents_count, 1)
        self.assertEqual(len(cit_exp.inter_result_citations), 1)
        self.assertEqual(cit_exp.inter_result_citations[0]["target_document_key"], "2023_INSC_1007")
        self.assertIn("doctrinal_caveat", cit_exp.__dict__)

    def test_schema_required_keys(self):
        # Ensure schema has all top-level required fields
        required = EXPLAINABLE_SEARCH_SCHEMA["required"]
        self.assertIn("query", required)
        self.assertIn("mode", required)
        self.assertIn("results", required)
        self.assertIn("execution_profile_ms", required)
        self.assertIn("query_analysis", required)


if __name__ == "__main__":
    unittest.main()

