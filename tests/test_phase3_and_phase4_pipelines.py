"""
Focused unit tests for Phase 3 (NLP-only) and Phase 4 (Independent LLM) precedent retrieval pipelines.
"""

import json
import os
import sys
import unittest
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.llm.client import LLMResponse, TokenUsage
from src.llm.corpus_validator import CorpusValidator
from src.llm.pipeline import LLMSearchPipeline
from src.retrieval.temporal_and_enrichment import is_prior_or_same_date, parse_legal_date


class TestTemporalAndCorpusValidation(unittest.TestCase):
    def test_temporal_filtering_blocks_future_cases(self):
        q_date = parse_legal_date("2023-12-31")
        self.assertTrue(is_prior_or_same_date("20-11-2023", 2023, q_date))
        self.assertFalse(is_prior_or_same_date("15-03-2024", 2024, q_date))
        self.assertFalse(is_prior_or_same_date(None, 2025, q_date))

    def test_corpus_validator_rejects_hallucinations_and_future_cases(self):
        validator = CorpusValidator()
        candidates = [
            {"document_key": "2023_INSC_1004", "case_name": "Fake Name", "citation": "Fake Cit", "snippet": "test"},
            {"document_key": "2099_INSC_9999", "case_name": "Hallucinated Case", "citation": "2099 INSC 9999", "snippet": "fake"},
            {"document_key": "2024_INSC_7", "case_name": "2024 Case", "snippet": "future"},
        ]
        validated = validator.validate_and_filter_candidates(candidates, query_date="2023-12-31")
        self.assertEqual(len(validated), 1)
        self.assertEqual(validated[0]["document_key"], "2023_INSC_1004")
        # Canonicalized from source_lookup.parquet, not fake name
        self.assertNotEqual(validated[0]["case_name"], "Fake Name")
        self.assertTrue(validated[0]["corpus_verified"])

    def test_validate_answer_citations(self):
        validator = CorpusValidator()
        ans = "See 2023 INSC 1004 and fabricated 2099 INSC 9999."
        res = validator.validate_answer_citations(ans, [{"document_key": "2023_INSC_1004"}])
        self.assertEqual(res["total_insc_citations_in_text"], 2)
        self.assertEqual(res["verified_count"], 1)
        self.assertEqual(res["unverified_citations"], ["2099 INSC 9999"])
        self.assertEqual(res["citation_validity_rate"], 0.5)


class TestIndependentLLMPipeline(unittest.TestCase):
    def test_live_llm_3stage_retrieval_with_hallucination_guard(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {
                "document_key": "2023_INSC_1004",
                "snippet": "Section 302 IPC conviction based on circumstantial evidence.",
                "rrf_score": 0.03,
                "page_start": 1,
                "page_end": 2,
            },
            {
                "document_key": "2023_INSC_1008",
                "snippet": "Anticipatory bail under Section 438 CrPC and Article 21.",
                "rrf_score": 0.025,
                "page_start": 3,
                "page_end": 4,
            },
        ]

        mock_llm = MagicMock()
        stage1_resp = LLMResponse(
            success=True,
            content=json.dumps({
                "facts": ["Accused convicted under Section 302 IPC"],
                "legal_issues": ["Standard for circumstantial evidence"],
                "statutes": ["Section 302 IPC"],
                "search_queries": ["Section 302 IPC circumstantial evidence"],
            }),
            provider="openai",
            model="gpt-4o-mini",
            latency_ms=120.0,
            usage=TokenUsage(prompt_tokens=80, completion_tokens=40, total_tokens=120),
        )
        # Stage 3 attempts to inject a hallucinated key 2099_INSC_1 which must be rejected
        stage3_resp = LLMResponse(
            success=True,
            content=json.dumps([
                {"document_key": "2099_INSC_1", "relevance_score": 10.0, "relevance_reasoning": "Hallucinated"},
                {"document_key": "2023_INSC_1004", "relevance_score": 9.2, "relevance_reasoning": "Directly on Section 302 IPC."},
                {"document_key": "2023_INSC_1008", "relevance_score": 3.0, "relevance_reasoning": "Bail case, less relevant."},
            ]),
            provider="openai",
            model="gpt-4o-mini",
            latency_ms=200.0,
            usage=TokenUsage(prompt_tokens=200, completion_tokens=60, total_tokens=260),
        )
        mock_llm.generate.side_effect = [stage1_resp, stage3_resp]

        pipeline = LLMSearchPipeline(retriever=mock_retriever, llm_client=mock_llm, auto_load=False)
        out = pipeline.retrieve_precedents("Section 302 IPC circumstantial evidence", top_k=2)

        self.assertTrue(out["success"])
        self.assertEqual(out["execution_mode"], "live_llm")
        self.assertFalse(out["is_fallback"])
        self.assertIn("2099_INSC_1", out["hallucinated_keys_rejected"])
        self.assertEqual(len(out["precedents"]), 2)
        self.assertEqual(out["precedents"][0]["document_key"], "2023_INSC_1004")
        self.assertEqual(out["telemetry"]["token_usage"]["total_tokens"], 380)

    def test_offline_fallback_explicitly_flagged(self):
        mock_retriever = MagicMock()
        mock_retriever.retrieve.return_value = [
            {"document_key": "2023_INSC_1004", "snippet": "Section 302 IPC.", "rrf_score": 0.03}
        ]
        mock_llm = MagicMock()
        mock_llm.generate.return_value = LLMResponse(
            success=False,
            content="",
            provider="openai",
            model="gpt-4o-mini",
            latency_ms=0.0,
            error="Missing API key",
            is_fallback=True,
        )

        pipeline = LLMSearchPipeline(retriever=mock_retriever, llm_client=mock_llm, auto_load=False)
        out = pipeline.retrieve_precedents("Section 302 IPC", top_k=1)

        self.assertTrue(out["success"])
        self.assertEqual(out["execution_mode"], "offline_fallback")
        self.assertTrue(out["is_fallback"])
        self.assertEqual(out["telemetry"]["token_usage"]["total_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
