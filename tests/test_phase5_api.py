"""
tests/test_phase5_api.py - Comprehensive Integration Tests for Phase 5 FastAPI Endpoints.
Tests every endpoint with real corpus data, real trained models, and a real PyMuPDF PDF upload.
"""

import os
import sys
import time
import unittest

import pymupdf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.main import app


class TestPhase5BackendAPIs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def test_01_health_and_metadata_endpoints(self):
        r = self.client.get("/api/health")
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["initialized"])
        self.assertIn("supervised_reranker", data["models"])

        r_mod = self.client.get("/api/models/metadata")
        self.assertEqual(r_mod.status_code, 200)
        self.assertIn("legal_ner", r_mod.json()["models"])

        r_bench = self.client.get("/api/benchmarks")
        self.assertEqual(r_bench.status_code, 200)
        self.assertIsNotNone(r_bench.json()["phase3_nlp_benchmark"])
        self.assertIsNotNone(r_bench.json()["phase4_nlp_vs_llm"])

        r_ds = self.client.get("/api/datasets/stats")
        self.assertEqual(r_ds.status_code, 200)
        self.assertEqual(r_ds.json()["corpus"]["total_judgments"], 2488)

    def test_02_nlp_search_all_methods_caching_and_temporal(self):
        for method in ["bm25", "sbert", "rrf", "supervised_reranker", "rr_entity_hybrid", "tfidf", "bow"]:
            r = self.client.post(
                "/api/nlp/search",
                json={"query": "Section 302 IPC murder circumstantial evidence", "method": method, "top_k": 3, "query_date": "2023-12-31"},
            )
            self.assertEqual(r.status_code, 200, f"Method {method} failed: {r.text}")
            body = r.json()
            self.assertFalse(body["llm_used"])
            self.assertGreater(len(body["results"]), 0)
            for item in body["results"]:
                if item.get("judgment_year") is not None:
                    self.assertLessEqual(item["judgment_year"], 2023)

        # Verify cache hit on repeat call
        r2 = self.client.post(
            "/api/nlp/search",
            json={"query": "Section 302 IPC murder circumstantial evidence", "method": "rr_entity_hybrid", "top_k": 3, "query_date": "2023-12-31"},
        )
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.json()["cached"])

    def test_03_compare_and_async_llm_jobs(self):
        r_cmp = self.client.post(
            "/api/compare",
            json={"query": "anticipatory bail under Section 438 CrPC", "top_k": 3, "force_fallback": True},
        )
        self.assertEqual(r_cmp.status_code, 200)
        cmp_data = r_cmp.json()
        self.assertEqual(cmp_data["llm"]["execution_mode"], "offline_fallback")
        self.assertIn("jaccard_overlap", cmp_data["comparison"])

        r_job = self.client.post(
            "/api/llm/jobs",
            json={"query": "anticipatory bail under Section 438 CrPC", "top_k": 3, "force_fallback": True},
        )
        self.assertEqual(r_job.status_code, 200)
        job_id = r_job.json()["job_id"]

        for _ in range(20):
            r_poll = self.client.get(f"/api/llm/jobs/{job_id}")
            self.assertEqual(r_poll.status_code, 200)
            if r_poll.json()["status"] in ("completed", "failed"):
                break
            time.sleep(0.2)
        self.assertEqual(r_poll.json()["status"], "completed")

        r_hist = self.client.get("/api/llm/history")
        self.assertEqual(r_hist.status_code, 200)
        self.assertGreater(r_hist.json()["total"], 0)

    def test_04_pdf_upload_text_analysis_and_nlp_lab(self):
        # Build a real 2-page PDF in memory with PyMuPDF
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "IN THE SUPREME COURT OF INDIA\nCriminal Appeal No. 1234 of 2023.\nThe appellant was convicted under Section 302 of the Indian Penal Code.")
        p2 = doc.new_page()
        p2.insert_text((72, 72), "Whether circumstantial evidence alone suffices for conviction? Held, the chain of circumstances must be complete as in 2023 INSC 1004.")
        pdf_bytes = doc.tobytes()
        doc.close()

        r_pdf = self.client.post(
            "/api/analyze/pdf",
            files={"file": ("sample_appeal.pdf", pdf_bytes, "application/pdf")},
        )
        self.assertEqual(r_pdf.status_code, 200, r_pdf.text)
        pdf_data = r_pdf.json()
        self.assertEqual(pdf_data["total_pages"], 2)
        self.assertGreater(len(pdf_data["extractive_summary"]), 0)
        self.assertIn("INDIAN PENAL CODE", pdf_data["statutes"])

        r_lab = self.client.post(
            "/api/nlp/lab",
            json={"text": "The Supreme Court of India interpreted Section 482 CrPC in New Delhi.", "include_embeddings": True},
        )
        self.assertEqual(r_lab.status_code, 200)
        lab_data = r_lab.json()
        self.assertGreater(len(lab_data["spacy_tokens"]), 5)
        self.assertEqual(lab_data["embedding"]["dimension"], 384)

    def test_05_cases_and_citation_network(self):
        r_cases = self.client.get("/api/cases?year=2023&limit=5")
        self.assertEqual(r_cases.status_code, 200)
        self.assertEqual(len(r_cases.json()["cases"]), 5)

        r_net = self.client.get("/api/citations/network?case_id=2024_INSC_7")
        self.assertEqual(r_net.status_code, 200)
        self.assertGreaterEqual(r_net.json()["node_count"], 1)


if __name__ == "__main__":
    unittest.main()
