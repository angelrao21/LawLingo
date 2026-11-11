"""
test_hybrid.py - Comprehensive Unit Test Suite for LawLingo Hybrid Legal Retrieval (RRF).

Covers all 16 required capabilities using lightweight synthetic fixtures and mocks:
1. Correct RRF score calculation formula.
2. Candidate ranked highly by both retrievers.
3. Candidate appearing in BM25 only.
4. Candidate appearing in semantic results only.
5. Duplicate IDs within candidate lists.
6. Deterministic tie-breaking.
7. Empty queries.
8. Empty BM25 results.
9. Empty semantic results.
10. Both retrievers returning no results.
11. Invalid top-K and candidate depth.
12. Missing optional metadata.
13. Correct mapping of chunk IDs to judgment IDs.
14. Document-level aggregation.
15. Correct evidence and page metadata preservation.
16. Fusion weight configuration and regression compatibility.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.retrieval.hybrid_retriever import HybridRetriever


class TestHybridRetriever(unittest.TestCase):

    def setUp(self):
        # Create mock retrievers
        self.mock_bm25 = MagicMock()
        self.mock_semantic = MagicMock()

        self.retriever = HybridRetriever(
            bm25_retriever=self.mock_bm25,
            semantic_retriever=self.mock_semantic,
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

    def test_01_rrf_score_calculation(self):
        """Test exact mathematical formulation of Reciprocal Rank Fusion."""
        # Candidate at BM25 rank 1, Semantic rank 2
        # RRF = 1.0 / (60 + 1) + 1.0 / (60 + 2) = 1/61 + 1/62 = 0.01639344 + 0.01612903 = 0.032522
        bm25_res = [{
            "rank": 1,
            "score": 10.5,
            "chunk_id": "c1",
            "document_key": "d1",
            "case_name": "Case One",
        }]
        sem_res = [{
            "rank": 2,
            "score": 0.85,
            "chunk_id": "c1",
            "document_key": "d1",
            "case_name": "Case One",
        }]

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=1,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(len(fused), 1)
        expected_score = (1.0 / 61.0) + (1.0 / 62.0)
        self.assertAlmostEqual(fused[0]["rrf_score"], expected_score, places=5)
        self.assertEqual(fused[0]["bm25_rank"], 1)
        self.assertEqual(fused[0]["semantic_rank"], 2)
        self.assertEqual(fused[0]["contributing_retrievers"], ["bm25", "semantic"])

    def test_02_candidate_ranked_highly_by_both(self):
        """Test candidate in both systems ranks higher than candidate in only one system."""
        bm25_res = [
            {"rank": 1, "score": 20.0, "chunk_id": "c_both", "document_key": "d1", "case_name": "Mutual Hit"},
            {"rank": 2, "score": 15.0, "chunk_id": "c_bm25_only", "document_key": "d2", "case_name": "BM25 Only"},
        ]
        sem_res = [
            {"rank": 1, "score": 0.90, "chunk_id": "c_sem_only", "document_key": "d3", "case_name": "Semantic Only"},
            {"rank": 2, "score": 0.80, "chunk_id": "c_both", "document_key": "d1", "case_name": "Mutual Hit"},
        ]

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=3,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        # c_both has (1/61 + 1/62) = ~0.0325
        # c_sem_only has (1/61) = ~0.01639
        # c_bm25_only has (1/62) = ~0.01612
        self.assertEqual(fused[0]["chunk_id"], "c_both")
        self.assertEqual(fused[1]["chunk_id"], "c_sem_only")
        self.assertEqual(fused[2]["chunk_id"], "c_bm25_only")

    def test_03_candidate_in_bm25_only(self):
        """Test candidate appearing in BM25 only has semantic contribution 0."""
        bm25_res = [{"rank": 1, "score": 10.0, "chunk_id": "c_bm", "document_key": "d_bm"}]
        sem_res = []

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=5,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["chunk_id"], "c_bm")
        self.assertEqual(fused[0]["bm25_rank"], 1)
        self.assertIsNone(fused[0]["semantic_rank"])
        self.assertEqual(fused[0]["contributing_retrievers"], ["bm25"])
        self.assertEqual(fused[0]["semantic_rrf_contribution"], 0.0)

    def test_04_candidate_in_semantic_only(self):
        """Test candidate appearing in Semantic only has BM25 contribution 0."""
        bm25_res = []
        sem_res = [{"rank": 1, "score": 0.88, "chunk_id": "c_sem", "document_key": "d_sem"}]

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=5,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["chunk_id"], "c_sem")
        self.assertIsNone(fused[0]["bm25_rank"])
        self.assertEqual(fused[0]["semantic_rank"], 1)
        self.assertEqual(fused[0]["contributing_retrievers"], ["semantic"])
        self.assertEqual(fused[0]["bm25_rrf_contribution"], 0.0)

    def test_05_duplicate_ids_within_retriever(self):
        """Ensure duplicate IDs within the same retriever candidate list are deduplicated without double counting."""
        bm25_res = [
            {"rank": 1, "score": 10.0, "chunk_id": "c_dup", "document_key": "d1"},
            {"rank": 5, "score": 5.0, "chunk_id": "c_dup", "document_key": "d1"},  # Duplicate
        ]
        sem_res = []

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=5,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(len(fused), 1)
        # Should only count rank 1
        self.assertAlmostEqual(fused[0]["rrf_score"], 1.0 / 61.0, places=5)

    def test_06_deterministic_tie_breaking(self):
        """Ensure equal RRF scores are broken deterministically by item identifier."""
        # Both candidates appear at rank 1 in BM25 only, scores are equal
        bm25_res = [
            {"rank": 1, "score": 10.0, "chunk_id": "chunk_Z", "document_key": "d2"},
            {"rank": 1, "score": 10.0, "chunk_id": "chunk_A", "document_key": "d1"},
        ]
        sem_res = []

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=2,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(len(fused), 2)
        # chunk_A comes before chunk_Z alphabetically
        self.assertEqual(fused[0]["chunk_id"], "chunk_A")
        self.assertEqual(fused[1]["chunk_id"], "chunk_Z")

    def test_07_empty_and_whitespace_queries(self):
        """Test empty queries return empty list without calling underlying retrievers."""
        self.assertEqual(self.retriever.retrieve(""), [])
        self.assertEqual(self.retriever.retrieve("   "), [])
        self.assertEqual(self.retriever.retrieve(None), [])
        self.mock_bm25.retrieve.assert_not_called()
        self.mock_semantic.retrieve.assert_not_called()

    def test_08_empty_bm25_results(self):
        """Test system works normally when BM25 returns no results."""
        self.mock_bm25.retrieve.return_value = []
        self.mock_semantic.retrieve.return_value = [
            {"rank": 1, "score": 0.75, "chunk_id": "c1", "document_key": "d1", "case_name": "Solo Semantic"}
        ]

        res = self.retriever.retrieve("valid query", top_k=5)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["chunk_id"], "c1")
        self.assertEqual(res[0]["contributing_retrievers"], ["semantic"])

    def test_09_empty_semantic_results(self):
        """Test system works normally when Semantic returns no results."""
        self.mock_bm25.retrieve.return_value = [
            {"rank": 1, "score": 25.0, "chunk_id": "c1", "document_key": "d1", "case_name": "Solo BM25"}
        ]
        self.mock_semantic.retrieve.return_value = []

        res = self.retriever.retrieve("valid query", top_k=5)
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0]["chunk_id"], "c1")
        self.assertEqual(res[0]["contributing_retrievers"], ["bm25"])

    def test_10_both_retrievers_empty(self):
        """Test system gracefully returns empty list when both retrievers return nothing."""
        self.mock_bm25.retrieve.return_value = []
        self.mock_semantic.retrieve.return_value = []

        res = self.retriever.retrieve("obscure query", top_k=5)
        self.assertEqual(res, [])

    def test_11_invalid_top_k_and_candidate_depth(self):
        """Test that invalid top_k or candidate_depth raises ValueError."""
        with self.assertRaises(ValueError):
            self.retriever.retrieve("query", top_k=0)
        with self.assertRaises(ValueError):
            self.retriever.retrieve("query", top_k=-5)
        with self.assertRaises(ValueError):
            self.retriever.retrieve("query", top_k=5, candidate_depth=0)
        with self.assertRaises(ValueError):
            self.retriever.retrieve("query", top_k=5, candidate_depth=-1)

    def test_12_missing_optional_metadata(self):
        """Test results are resilient to missing optional fields."""
        bm25_res = [{
            "rank": 1,
            "score": 10.0,
            "chunk_id": "c1",
            "document_key": "d1",
            "case_name": None,
            "citation": None,
            "judgment_year": None,
        }]
        sem_res = []

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=1,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(fused[0]["case_name"], "Unknown Title")
        self.assertIsNone(fused[0]["citation"])
        self.assertIsNone(fused[0]["judgment_year"])

    def test_13_chunk_to_judgment_id_mapping(self):
        """Verify chunk IDs map accurately to document keys."""
        bm25_res = [{
            "rank": 1,
            "score": 12.0,
            "chunk_id": "2023_INSC_1008_c0005",
            "document_key": "2023_INSC_1008",
            "case_id": "2023 INSC 1008",
            "case_name": "Priya Indoria v. State",
        }]
        sem_res = []

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=1,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(fused[0]["chunk_id"], "2023_INSC_1008_c0005")
        self.assertEqual(fused[0]["document_key"], "2023_INSC_1008")
        self.assertEqual(fused[0]["case_id"], "2023 INSC 1008")

    def test_14_document_level_aggregation(self):
        """Test document-level fusion merges by document_key and preserves highest evidence chunk."""
        bm25_docs = [{
            "rank": 1,
            "score": 25.0,
            "document_key": "doc_alpha",
            "case_name": "Alpha Case",
            "evidence_chunk_id": "doc_alpha_c001",
            "evidence_chunk_score": 25.0,
            "evidence_chunk_snippet": "BM25 snippet",
            "page_start": 2,
            "page_end": 3,
        }]
        sem_docs = [{
            "rank": 1,
            "score": 0.85,
            "document_key": "doc_alpha",
            "case_name": "Alpha Case",
            "evidence_chunk_id": "doc_alpha_c005",
            "evidence_chunk_score": 0.85,
            "evidence_chunk_snippet": "Semantic snippet",
            "page_start": 10,
            "page_end": 10,
        }]

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_docs,
            semantic_candidates=sem_docs,
            top_k=1,
            mode="document",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0]["document_key"], "doc_alpha")
        self.assertEqual(fused[0]["contributing_retrievers"], ["bm25", "semantic"])
        self.assertIn("evidence_chunk_snippet", fused[0])
        self.assertIn("page_start", fused[0])

    def test_15_evidence_and_page_preservation(self):
        """Ensure evidence snippets and page boundaries are accurately preserved in chunk mode."""
        bm25_res = [{
            "rank": 1,
            "score": 15.0,
            "chunk_id": "c_page_test",
            "document_key": "d_test",
            "snippet": "Crucial statutory excerpt regarding bail.",
            "page_start": 14,
            "page_end": 15,
        }]
        sem_res = []

        fused = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=1,
            mode="chunk",
            rrf_k=60,
            w_bm25=1.0,
            w_semantic=1.0,
        )

        self.assertEqual(fused[0]["page_start"], 14)
        self.assertEqual(fused[0]["page_end"], 15)
        self.assertEqual(fused[0]["snippet"], "Crucial statutory excerpt regarding bail.")

    def test_16_fusion_weights_configuration(self):
        """Test asymmetric weights alter candidate ranking appropriately."""
        # Candidate 1: BM25 rank 1 (contrib: w_bm25 / 61)
        # Candidate 2: Semantic rank 1 (contrib: w_sem / 61)
        bm25_res = [{"rank": 1, "score": 20.0, "chunk_id": "c_bm_star", "document_key": "d1"}]
        sem_res = [{"rank": 1, "score": 0.95, "chunk_id": "c_sem_star", "document_key": "d2"}]

        # Heavily weight BM25: w_bm25 = 2.0, w_sem = 0.5
        fused_bm = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=2,
            mode="chunk",
            rrf_k=60,
            w_bm25=2.0,
            w_semantic=0.5,
        )
        self.assertEqual(fused_bm[0]["chunk_id"], "c_bm_star")

        # Heavily weight Semantic: w_bm25 = 0.5, w_sem = 2.0
        fused_sem = self.retriever._fuse_candidates(
            bm25_candidates=bm25_res,
            semantic_candidates=sem_res,
            top_k=2,
            mode="chunk",
            rrf_k=60,
            w_bm25=0.5,
            w_semantic=2.0,
        )
        self.assertEqual(fused_sem[0]["chunk_id"], "c_sem_star")


if __name__ == "__main__":
    unittest.main()
