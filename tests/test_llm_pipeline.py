"""
tests/test_llm_pipeline.py - Comprehensive Unit and Integration Tests for LLM Legal Search.

Tests:
1. LLMProviderConfig: Key discovery and provider auto-detection.
2. LLMClient: Error handling, missing key graceful fallback, and mock API parsing.
3. LegalPromptBuilder: Anti-hallucination prompt construction and grounded extractive synthesis.
4. LLMSearchPipeline: End-to-end retrieval, prompt assembly, telemetry, and fallback modes.
5. FastAPI Endpoints: /api/llm/status and /api/llm/search integration.
"""

import os
import sys
import unittest
from unittest.mock import patch, MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.llm.client import LLMClient, LLMProviderConfig, LLMResponse, TokenUsage
from src.llm.prompt_builder import LegalPromptBuilder, SYSTEM_PROMPT
from src.llm.pipeline import LLMSearchPipeline


class TestLLMProviderConfig(unittest.TestCase):
    """Tests environment variable detection and key handling."""

    def test_default_models_defined(self):
        for provider in ["gemini", "openai", "groq", "anthropic", "custom"]:
            self.assertIn(provider, LLMProviderConfig.DEFAULT_MODELS)

    def test_detect_available_providers(self):
        detected = LLMProviderConfig.detect_available_providers()
        self.assertIsInstance(detected, dict)
        self.assertIn("gemini", detected)
        self.assertIn("openai", detected)
        self.assertIn("groq", detected)

    @patch.object(LLMProviderConfig, "_load_dotenv_safely")
    @patch.dict(os.environ, {"GEMINI_API_KEY": "test-key-123", "OPENAI_API_KEY": ""}, clear=True)
    def test_key_resolution_gemini(self, _mock_dotenv):
        key = LLMProviderConfig.get_api_key("gemini")
        self.assertEqual(key, "test-key-123")
        self.assertEqual(LLMProviderConfig.get_default_provider(), "gemini")

    @patch.object(LLMProviderConfig, "_load_dotenv_safely")
    @patch.dict(os.environ, {"OPENAI_API_KEY": "sk-test-456", "GEMINI_API_KEY": ""}, clear=True)
    def test_key_resolution_openai(self, _mock_dotenv):
        key = LLMProviderConfig.get_api_key("openai")
        self.assertEqual(key, "sk-test-456")
        self.assertEqual(LLMProviderConfig.get_default_provider(), "openai")


class TestLLMClient(unittest.TestCase):
    """Tests LLMClient invocation and error resilience."""

    def test_missing_api_key_graceful_handling(self):
        """Client must return clean error object rather than crashing if key is missing."""
        client = LLMClient(provider="openai", api_key="")
        resp = client.generate("system prompt", "user query")
        self.assertFalse(resp.success)
        self.assertTrue(resp.is_fallback)
        self.assertIn("Missing API key", resp.error)
        self.assertEqual(resp.latency_ms, 0.0)

    @patch("requests.post")
    def test_gemini_success_mock(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "candidates": [
                {
                    "content": {
                        "parts": [{"text": "Under Article 21, anticipatory bail is an essential facet of liberty."}]
                    }
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 120,
                "candidatesTokenCount": 18,
                "totalTokenCount": 138,
            },
        }
        mock_post.return_value = mock_resp

        client = LLMClient(provider="gemini", api_key="fake-gemini-key")
        resp = client.generate("Sys prompt", "User prompt")

        self.assertTrue(resp.success)
        self.assertIn("anticipatory bail", resp.content)
        self.assertEqual(resp.usage.total_tokens, 138)
        self.assertFalse(resp.is_fallback)

    @patch("requests.post")
    def test_openai_success_mock(self, mock_post):
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [
                {"message": {"content": "Section 482 of CrPC preserves the inherent powers of the High Court."}}
            ],
            "usage": {
                "prompt_tokens": 150,
                "completion_tokens": 25,
                "total_tokens": 175,
            },
        }
        mock_post.return_value = mock_resp

        client = LLMClient(provider="openai", api_key="fake-openai-key")
        resp = client.generate("Sys prompt", "User prompt")

        self.assertTrue(resp.success)
        self.assertIn("Section 482", resp.content)
        self.assertEqual(resp.usage.total_tokens, 175)


class TestLegalPromptBuilder(unittest.TestCase):
    """Tests prompt construction and anti-hallucination grounding."""

    def setUp(self):
        self.builder = LegalPromptBuilder()
        self.sample_results = [
            {
                "document_key": "2023_INSC_1008",
                "case_name": "Priya Indoria v. State of Karnataka",
                "citation": "[2023] 15 S.C.R. 525",
                "judgment_year": 2023,
                "judge": "B.V. Nagarathna",
                "rrf_score": 0.0310,
                "evidence_chunk_snippet": "Anticipatory bail protects personal liberty under Article 21.",
            }
        ]

    def test_system_prompt_rules(self):
        self.assertIn("ZERO HALLUCINATION", SYSTEM_PROMPT)
        self.assertIn("CITATION DISCIPLINE", SYSTEM_PROMPT)
        self.assertIn("Supreme Court of India", SYSTEM_PROMPT)

    def test_build_user_prompt(self):
        prompt = self.builder.build_user_prompt("anticipatory bail query", self.sample_results)
        self.assertIn("Priya Indoria", prompt)
        self.assertIn("[2023] 15 S.C.R. 525", prompt)
        self.assertIn("Article 21", prompt)
        self.assertIn("B.V. Nagarathna", prompt)

    def test_extractive_fallback_generation(self):
        fallback_text = self.builder.generate_grounded_extractive_fallback(
            "anticipatory bail", self.sample_results, reason="Key missing test"
        )
        self.assertIn("Executive Legal Summary", fallback_text)
        self.assertIn("Priya Indoria", fallback_text)
        self.assertIn("[2023] 15 S.C.R. 525", fallback_text)
        self.assertIn("Key missing test", fallback_text)


class TestLLMSearchPipeline(unittest.TestCase):
    """Tests end-to-end pipeline execution with HybridRetriever integration."""

    @classmethod
    def setUpClass(cls):
        # Set offline flags to ensure no network calls to HuggingFace
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        cls.pipeline = LLMSearchPipeline(auto_load=True)

    def test_empty_query(self):
        res = self.pipeline.search_and_answer("")
        self.assertFalse(res["success"])
        self.assertIn("empty", res["error"].lower())

    def test_grounded_extractive_fallback_execution(self):
        """Tests pipeline when force_fallback is True (offline verifiable)."""
        res = self.pipeline.search_and_answer(
            query="anticipatory bail and personal liberty",
            top_k=2,
            mode="document",
            force_fallback=True,
        )
        self.assertTrue(res["success"])
        self.assertTrue(res["is_fallback"])
        self.assertEqual(res["total_retrieved"], 2)
        self.assertGreater(len(res["llm_answer"]), 100)
        self.assertIn("telemetry", res)
        self.assertGreater(res["telemetry"]["retrieval_latency_ms"], 0.0)
        self.assertGreater(res["telemetry"]["total_latency_ms"], 0.0)

        # Check that retrieved judgments are authentic
        top_doc = res["retrieved_judgments"][0]
        self.assertIn("case_name", top_doc)
        self.assertIn("citation", top_doc)
        self.assertIn("rrf_score", top_doc)

    def test_missing_key_graceful_fallback(self):
        """When an invalid or absent key is provided, pipeline must not crash."""
        res = self.pipeline.search_and_answer(
            query="quashing of FIR Section 482",
            top_k=2,
            provider="openai",  # Key is missing in test environment
        )
        self.assertTrue(res["success"])
        self.assertTrue(res["is_fallback"])
        self.assertIn("Missing API key", res["fallback_reason"])
        self.assertIn("Section 482", res["llm_answer"])


class TestFastAPILLMEndpoints(unittest.TestCase):
    """Tests FastAPI /api/llm/* endpoints."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from app.main import app, app_state
        from src.llm import LLMSearchPipeline
        from src.explainability.search_explainer import SearchExplainer

        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"

        # Initialize app_state if not running in full lifespan
        if not app_state["initialized"]:
            explainer = SearchExplainer(auto_load=True)
            app_state["explainer"] = explainer
            app_state["intelligence_service"] = explainer.service
            app_state["llm_pipeline"] = LLMSearchPipeline(retriever=explainer.retriever)
            app_state["initialized"] = True

        cls.client = TestClient(app)

    def test_api_llm_status(self):
        resp = self.client.get("/api/llm/status")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ready")
        self.assertIn("active_default_provider", data)
        self.assertIn("provider_configurations", data)

    def test_api_llm_search_fallback(self):
        payload = {
            "query": "twin conditions under Section 45 PMLA",
            "top_k": 2,
            "mode": "document",
            "force_fallback": True,
        }
        resp = self.client.post("/api/llm/search", json=payload)
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["success"])
        self.assertTrue(data["is_fallback"])
        self.assertEqual(len(data["retrieved_judgments"]), 2)
        self.assertIn("telemetry", data)

    def test_api_llm_search_empty_query(self):
        payload = {
            "query": "   ",
            "top_k": 2,
        }
        resp = self.client.post("/api/llm/search", json=payload)
        self.assertEqual(resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()

