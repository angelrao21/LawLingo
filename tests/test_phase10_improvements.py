"""
tests/test_phase10_improvements.py - Phase 10 Research Validation & API Tests.
"""

import json
import os
import unittest
from fastapi.testclient import TestClient

from app.main import app


class TestPhase10Improvements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cm = TestClient(app)
        cls.client = cls._cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._cm.__exit__(None, None, None)

    def test_phase10_retrieval_report_and_human_queue_integrity(self):
        path = "data/reports/retrieval_evaluation/phase10_retrieval_validation.json"
        self.assertTrue(os.path.exists(path))
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.assertIn("reranker_v2", data)
        self.assertIn("held_out_test_comparison", data)
        for row in data["held_out_test_comparison"]:
            self.assertLessEqual(row["ndcg_at_5"], 1.0)
            self.assertLessEqual(row["ndcg_at_10"], 1.0)

        queue_path = data["benchmark_audit"]["human_annotation_queue_path"]
        self.assertTrue(os.path.exists(queue_path))
        with open(queue_path, "r", encoding="utf-8") as f:
            txt = f.read()
        self.assertIn("UNVERIFIED_CANDIDATE_FOR_HUMAN_REVIEW", txt)

    def test_benchmarks_and_models_metadata_endpoints(self):
        b_resp = self.client.get("/api/benchmarks")
        self.assertEqual(b_resp.status_code, 200)
        b_data = b_resp.json()
        self.assertIsNotNone(b_data.get("phase10_research_validation"))

        m_resp = self.client.get("/api/models/metadata")
        self.assertEqual(m_resp.status_code, 200)


if __name__ == "__main__":
    unittest.main()
