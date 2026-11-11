"""
tests/test_api_integration.py - Integration tests for LawLingo FastAPI Backend & Frontend Contract.

Verifies:
1. Health endpoint (/api/health) returns 200, corpus metadata, and model definitions.
2. Sample queries endpoint (/api/sample-queries) returns curated legal queries.
3. Search endpoint (/api/search) executes real hybrid search and returns:
   - RRF score, BM25 rank, Semantic rank
   - Deduplicated LegalNER entities
   - Rhetorical role paragraphs
   - Citation network and provenance
4. Search input validation (empty query, too short) properly rejects with 400/422.
5. Judgment endpoint (/api/judgment/{case_id}) returns authentic text from corpus.
6. Non-existent judgment returns 404.
7. Citations endpoint (/api/judgment/{case_id}/citations) returns resolved and external precedents.
8. Static frontend mount (/) serves compiled React application HTML.
"""

import os
import sys
import unittest
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath("."))

from app.main import app


class TestLawLingoAPIIntegration(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Using context manager to trigger lifespan startup
        cls.client_ctx = TestClient(app)
        cls.client = cls.client_ctx.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_ctx.__exit__(None, None, None)

    def test_01_health_check(self):
        """Verify /api/health returns status healthy and complete corpus specifications."""
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["initialized"])
        self.assertEqual(data["corpus"]["judgment_count"], 2488)
        self.assertEqual(data["corpus"]["chunk_count"], 70711)
        self.assertIn("BM25Okapi", data["models"]["lexical_retriever"])
        self.assertIn("InLegalBERT", data["models"]["legal_ner"])

    def test_02_sample_queries(self):
        """Verify /api/sample-queries returns non-empty list of curated queries."""
        resp = self.client.get("/api/sample-queries")
        self.assertEqual(resp.status_code, 200)
        queries = resp.json()
        self.assertIsInstance(queries, list)
        self.assertGreaterEqual(len(queries), 3)
        for q in queries:
            self.assertIn("title", q)
            self.assertIn("query", q)
            self.assertIn("category", q)

    def test_03_hybrid_search_end_to_end(self):
        """Verify /api/search executes real hybrid retrieval with full explainability enrichment."""
        payload = {
            "query": "anticipatory bail and personal liberty",
            "top_k": 3,
            "mode": "document",
        }
        resp = self.client.post("/api/search", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()

        self.assertEqual(data["query"], "anticipatory bail and personal liberty")
        self.assertGreater(data["total_retrieved"], 0)
        self.assertIn("execution_profile_ms", data)
        self.assertIn("query_analysis", data)
        self.assertIn("results", data)

        top_result = data["results"][0]
        self.assertEqual(top_result["rank"], 1)
        self.assertIn("document_key", top_result)
        self.assertIn("case_title", top_result)

        # Verify Retrieval Decomposition
        ret_exp = top_result["retrieval_explanation"]
        self.assertGreater(ret_exp["rrf_score"], 0.0)
        self.assertEqual(ret_exp["rrf_k"], 60)
        self.assertIsNotNone(ret_exp["bm25_rank"])
        self.assertIsNotNone(ret_exp["semantic_rank"])

        # Verify LegalNER Entities
        ent_exp = top_result["entity_explanation"]
        self.assertIn("all_unique_entities_by_type", ent_exp)
        self.assertIn("statutes_invoked", ent_exp)
        self.assertIn("sections_invoked", ent_exp)

        # Verify Rhetorical Evidence
        rhet_exp = top_result["rhetorical_evidence"]
        self.assertIn("role_counts", rhet_exp)
        self.assertIn("salient_paragraphs_by_role", rhet_exp)

        # Verify Citation Explanation
        cit_exp = top_result["citation_explanation"]
        self.assertIn("total_citations_count", cit_exp)
        self.assertIn("doctrinal_caveat", cit_exp)

        # Verify Provenance
        prov = top_result["provenance"]
        self.assertIn("source_text_file", prov)
        self.assertIn("offsets_verified", prov)

    def test_04_search_validation_errors(self):
        """Verify invalid or empty queries return appropriate HTTP errors."""
        # Empty query
        resp = self.client.post("/api/search", json={"query": "   ", "top_k": 5})
        self.assertIn(resp.status_code, [400, 422])

        # Too short query
        resp2 = self.client.post("/api/search", json={"query": "a", "top_k": 5})
        self.assertEqual(resp2.status_code, 422)

    def test_05_judgment_details_success(self):
        """Verify /api/judgment/{case_id} retrieves authentic text for a known case."""
        case_id = "2024_INSC_7"
        resp = self.client.get(f"/api/judgment/{case_id}")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["document_key"], case_id)
        self.assertEqual(data["year"], "2024")
        self.assertGreater(data["total_characters"], 1000)
        self.assertGreater(data["total_words"], 200)
        self.assertIn("full_text", data)
        self.assertIn("Vivek Kaisth", data["full_text"])

    def test_06_judgment_details_not_found(self):
        """Verify /api/judgment/{case_id} returns 404 for an invalid document key."""
        resp = self.client.get("/api/judgment/9999_INSC_999999")
        self.assertEqual(resp.status_code, 404)

    def test_07_judgment_citations(self):
        """Verify /api/judgment/{case_id}/citations extracts precedent citations."""
        case_id = "2024_INSC_7"
        resp = self.client.get(f"/api/judgment/{case_id}/citations")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["document_key"], case_id)
        self.assertIn("total_citations", data)
        self.assertIn("resolved_intra_corpus", data)
        self.assertIn("external_precedents", data)
        self.assertIn("doctrinal_caveat", data)

    def test_08_static_frontend_mount(self):
        """Verify root endpoint (/) serves the compiled React application."""
        resp = self.client.get("/")
        self.assertEqual(resp.status_code, 200)
        self.assertIn("text/html", resp.headers.get("content-type", ""))
        self.assertIn("LawLingo", resp.text)


if __name__ == "__main__":
    unittest.main()

