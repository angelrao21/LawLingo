"""
tests/test_assistant_api.py - Tests for Grounded Conversational Legal AI Layer.
"""

import unittest
from fastapi.testclient import TestClient

from app.main import app
from src.llm.conversation_engine import detect_query_intent


class TestAssistantAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cm = TestClient(app)
        cls.client = cls._cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._cm.__exit__(None, None, None)

    def test_intent_detection(self):
        self.assertEqual(detect_query_intent("Find Section 482 CrPC quashing cases"), "precedent_retrieval")
        self.assertEqual(detect_query_intent("Show citation network for this judgment"), "citation_exploration")
        self.assertEqual(detect_query_intent("Compare both cases"), "case_comparison")
        self.assertEqual(detect_query_intent("Summarize this judgment briefly"), "judgment_summarization")
        self.assertEqual(detect_query_intent("Explain why the first case held that", has_context=True), "follow_up_clarification")

    def test_session_isolation_and_follow_up(self):
        s_a = "test_sess_a"
        s_b = "test_sess_b"
        self.client.post("/api/assistant/reset", json={"session_id": s_a})
        self.client.post("/api/assistant/reset", json={"session_id": s_b})

        r1 = self.client.post(
            "/api/assistant/chat",
            json={
                "session_id": s_a,
                "message": "Section 302 IPC circumstantial evidence",
                "intelligence_mode": "smart",
                "top_k": 3,
            },
        )
        self.assertEqual(r1.status_code, 200)
        d1 = r1.json()
        self.assertEqual(d1["intent"], "precedent_retrieval")
        self.assertGreater(len(d1["active_cases"]), 0)
        self.assertIn("not probabilities of legal success", d1["disclaimer"])

        # Follow-up in Session A uses active_cases
        r2 = self.client.post(
            "/api/assistant/chat",
            json={
                "session_id": s_a,
                "message": "Explain what the first case held",
                "intelligence_mode": "nlp",
                "explanation_mode": "technical",
            },
        )
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r2.json()["intent"], "follow_up_clarification")

        # Session B must remain isolated (no active_cases from Session A)
        r_b = self.client.post(
            "/api/assistant/chat",
            json={
                "session_id": s_b,
                "message": "Explain why",
                "intelligence_mode": "nlp",
            },
        )
        self.assertEqual(r_b.status_code, 200)
        self.assertNotEqual(r_b.json()["intent"], "follow_up_clarification")

    def test_multilingual_hindi_chat_and_compare_mode(self):
        r = self.client.post(
            "/api/assistant/chat",
            json={
                "session_id": "test_sess_hi",
                "message": "उच्चतम न्यायालय धारा 482 CrPC याचिका रद्द करना",
                "intelligence_mode": "compare",
                "language": "hi",
                "force_fallback": True,
                "top_k": 3,
            },
        )
        self.assertEqual(r.status_code, 200)
        data = r.json()
        self.assertTrue(data["translation_used"])
        self.assertIsNotNone(data["comparison"])
        self.assertTrue(data["llm_result"]["is_fallback"])


if __name__ == "__main__":
    unittest.main()
