"""
tests/test_phase9_e2e.py - Phase 9 End-to-End User Journey, Edge Cases, and Verification Tests.
"""

import os
import sys
import unittest
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

from app.main import app
from app.services import BackendEngine
from src.llm.client import LLMClient


class TestPhase9EndToEndAndEdgeCases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client_cm = TestClient(app)
        cls.client = cls.client_cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_cm.__exit__(None, None, None)

    def test_01_full_user_journey_pdf_to_nlp_and_llm_compare(self):
        # 1. Upload authentic PDF -> extract summary & issues
        doc = pymupdf.open()
        p1 = doc.new_page()
        p1.insert_text((72, 72), "IN THE SUPREME COURT OF INDIA\nSection 302 IPC murder conviction based on circumstantial evidence and last seen theory.")
        pdf_bytes = doc.tobytes()
        doc.close()

        r_pdf = self.client.post("/api/analyze/pdf", files={"file": ("journey.pdf", pdf_bytes, "application/pdf")})
        self.assertEqual(r_pdf.status_code, 200)
        issues = r_pdf.json().get("legal_issues", [])
        query_text = issues[0] if issues else "Section 302 IPC murder circumstantial evidence"

        # 2. Run NLP search & side-by-side comparison
        r_nlp = self.client.post("/api/nlp/search", json={"query": query_text, "method": "rr_entity_hybrid", "top_k": 3})
        self.assertEqual(r_nlp.status_code, 200)
        self.assertGreater(len(r_nlp.json()["results"]), 0)

        r_cmp = self.client.post("/api/compare", json={"query": query_text, "top_k": 3, "force_fallback": True})
        self.assertEqual(r_cmp.status_code, 200)
        self.assertEqual(r_cmp.json()["llm"]["execution_mode"], "offline_fallback")

    def test_02_invalid_pdfs_and_empty_queries(self):
        # Non-PDF extension
        r_txt = self.client.post("/api/analyze/pdf", files={"file": ("bad.txt", b"hello", "text/plain")})
        self.assertEqual(r_txt.status_code, 400)

        # Corrupt PDF bytes
        r_corrupt = self.client.post("/api/analyze/pdf", files={"file": ("corrupt.pdf", b"%PDF-corrupt-garbage", "application/pdf")})
        self.assertEqual(r_corrupt.status_code, 400)

        # Empty PDF
        r_empty = self.client.post("/api/analyze/pdf", files={"file": ("empty.pdf", b"", "application/pdf")})
        self.assertEqual(r_empty.status_code, 400)

        # Whitespace query
        r_q = self.client.post("/api/nlp/search", json={"query": "   ", "method": "bm25", "top_k": 3})
        self.assertEqual(r_q.status_code, 400)

    def test_03_long_document_handling(self):
        long_text = ("Section 482 CrPC inherent powers of the High Court to quash FIR. " * 1000)[:60000]
        r_long = self.client.post("/api/analyze/text", json={"text": long_text, "document_id": "long_case"})
        self.assertEqual(r_long.status_code, 200)
        self.assertEqual(r_long.json()["total_characters"], 60000)

    def test_04_llm_quota_exhaustion_and_unavailable_model_fallback(self):
        # Simulate 429 quota exhaustion & 404 unavailable model in LLMClient
        mock_429 = MagicMock()
        mock_429.status_code = 429
        mock_429.text = "RESOURCE_EXHAUSTED: quota exceeded"

        with patch("requests.post", return_value=mock_429), patch("time.sleep"):
            client = LLMClient(provider="gemini", model="gemini-3-flash-preview", api_key="fake-key")
            resp = client.generate("sys", "user")
            self.assertFalse(resp.success)
            self.assertIn("429", resp.error)

        mock_404 = MagicMock()
        mock_404.status_code = 404
        mock_404.text = "Model not found"
        with patch("requests.post", return_value=mock_404):
            client = LLMClient(provider="gemini", model="nonexistent-model", api_key="fake-key")
            resp = client.generate("sys", "user")
            self.assertFalse(resp.success)
            self.assertIn("404", resp.error)

    def test_05_execution_mode_classification_and_artifacts(self):
        self.assertEqual(BackendEngine.classify_llm_execution_mode({"is_fallback": False, "telemetry": {"token_usage": {"total_tokens": 100}}}), "live_llm")
        self.assertEqual(BackendEngine.classify_llm_execution_mode({"is_fallback": True, "telemetry": {"token_usage": {"total_tokens": 50}}}), "partial_live_with_fallback")
        self.assertEqual(BackendEngine.classify_llm_execution_mode({"is_fallback": True, "telemetry": {"token_usage": {"total_tokens": 0}}}), "offline_fallback")

        # Verify checkpoints & Phase 7 benchmark consistency
        r_bench = self.client.get("/api/benchmarks")
        self.assertEqual(r_bench.status_code, 200)
        self.assertIsNotNone(r_bench.json()["phase7_research_validation"])

        r_meta = self.client.get("/api/models/metadata")
        self.assertEqual(r_meta.status_code, 200)
        self.assertGreater(r_meta.json()["models"]["legal_ner"]["evaluation"]["test_evaluation"]["overall_f1"], 0.5)


if __name__ == "__main__":
    unittest.main()
