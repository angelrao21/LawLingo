"""
tests/test_multilingual_api.py - Tests for Hindi/Spanish Query Translation & /api/translate.
"""

import unittest
from fastapi.testclient import TestClient
from app.main import app


class TestMultilingualAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._cm = TestClient(app)
        cls.client = cls._cm.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls._cm.__exit__(None, None, None)

    def test_hindi_query_translation_and_nlp_search(self):
        resp = self.client.post(
            "/api/nlp/search",
            json={
                "query": "उच्चतम न्यायालय धारा 482 CrPC याचिका रद्द करना",
                "method": "rr_entity_hybrid",
                "top_k": 3,
                "source_lang": "hi",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["translation_used"])
        self.assertEqual(data["source_lang"], "hi")
        self.assertIn("Section", data["translated_query"])
        self.assertEqual(len(data["results"]), 3)

    def test_spanish_query_translation_and_nlp_search(self):
        resp = self.client.post(
            "/api/nlp/search",
            json={
                "query": "libertad bajo fianza Artículo 21 Constitución",
                "method": "bm25",
                "top_k": 3,
                "source_lang": "es",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["translation_used"])
        self.assertEqual(data["source_lang"], "es")
        self.assertIn("bail", data["translated_query"].lower())
        self.assertEqual(len(data["results"]), 3)

    def test_translate_summary_endpoint(self):
        resp = self.client.post(
            "/api/translate",
            json={
                "text": "The Supreme Court granted bail under Article 21 of the Constitution.",
                "target_lang": "hi",
                "source_lang": "en",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["translation_used"])
        self.assertIn(data["translation_mode"], ("live_llm_translation", "offline_glossary_fallback"))
        self.assertTrue(len(data["translated_text"]) > 0)


if __name__ == "__main__":
    unittest.main()
