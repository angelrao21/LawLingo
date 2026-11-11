"""
src/llm/pipeline.py - Production LLM-Based Legal Search Pipeline for LawLingo.

Independent pipeline parallel to the deterministic NLP explainability pipeline:
1. Executes Hybrid Retrieval (BM25 + Semantic via RRF) to find top authentic judgments.
2. Formulates anti-hallucination prompt grounded in retrieved Supreme Court excerpts.
3. Invokes configured LLM provider (Gemini, OpenAI, Groq, Anthropic, or Custom).
4. Handles missing keys, API rate limits, and network errors gracefully with grounded extractive fallback.
5. Emits detailed telemetry: latency decomposition, token usage, and citation provenance.
"""

import os
import time
import logging
from typing import List, Dict, Any, Optional

from src.retrieval.hybrid_retriever import HybridRetriever
from src.llm.client import LLMClient, LLMResponse, LLMProviderConfig
from src.llm.prompt_builder import LegalPromptBuilder

logger = logging.getLogger("LawLingo.LLMPipeline")


class LLMSearchPipeline:
    """
    End-to-end LLM-augmented legal search pipeline.
    Reuses existing retrieval and data storage without altering any core models.
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        llm_client: Optional[LLMClient] = None,
        prompt_builder: Optional[LegalPromptBuilder] = None,
        auto_load: bool = True,
    ):
        if retriever is not None:
            self.retriever = retriever
        elif auto_load:
            logger.info("Initializing HybridRetriever for LLMSearchPipeline...")
            self.retriever = HybridRetriever.load()
        else:
            self.retriever = None

        self.llm_client = llm_client or LLMClient()
        self.prompt_builder = prompt_builder or LegalPromptBuilder()

    def search_and_answer(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "document",
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        max_tokens: int = 1500,
        force_fallback: bool = False,
    ) -> Dict[str, Any]:
        """
        Executes hybrid retrieval followed by grounded LLM synthesis.
        """
        t_start = time.perf_counter()
        clean_query = query.strip()
        if not clean_query:
            return {
                "success": False,
                "error": "Query cannot be empty.",
                "query": query,
                "llm_answer": "",
                "retrieved_judgments": [],
                "telemetry": {"total_latency_ms": 0.0},
            }

        # ── 1. Retrieval Phase ───────────────────────────────────────────────
        if self.retriever is None:
            self.retriever = HybridRetriever.load()

        t_retrieval_0 = time.perf_counter()
        retrieved_results = self.retriever.retrieve(
            query=clean_query,
            top_k=top_k,
            mode=mode,
        )
        retrieval_latency_ms = round((time.perf_counter() - t_retrieval_0) * 1000.0, 2)

        # ── 2. Empty Retrieval Guard ─────────────────────────────────────────
        if not retrieved_results:
            total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
            msg = (
                f"No judgments relevant to '{clean_query}' were found in the Supreme Court corpus (2023–2025). "
                "Unable to synthesize legal response."
            )
            return {
                "success": True,
                "query": clean_query,
                "llm_answer": msg,
                "is_fallback": True,
                "provider": "none",
                "model": "none",
                "retrieved_judgments": [],
                "total_retrieved": 0,
                "telemetry": {
                    "retrieval_latency_ms": retrieval_latency_ms,
                    "llm_latency_ms": 0.0,
                    "total_latency_ms": total_latency_ms,
                    "token_usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                },
                "status_message": "Empty retrieval result.",
            }

        # ── 3. Prompt Construction Phase ─────────────────────────────────────
        user_prompt = self.prompt_builder.build_user_prompt(clean_query, retrieved_results)
        system_prompt = self.prompt_builder.system_prompt

        # ── 4. LLM Generation Phase ──────────────────────────────────────────
        llm_response: Optional[LLMResponse] = None
        is_fallback = False
        fallback_reason = None

        if force_fallback:
            is_fallback = True
            fallback_reason = "Manual override: Grounded extractive fallback requested."
            llm_latency_ms = 0.0
            answer_text = self.prompt_builder.generate_grounded_extractive_fallback(
                clean_query, retrieved_results, reason=fallback_reason
            )
            active_provider = "extractive_fallback"
            active_model = "deterministic_provenance"
            token_usage = {"prompt_tokens": len(user_prompt.split()), "completion_tokens": len(answer_text.split()), "total_tokens": len(user_prompt.split()) + len(answer_text.split())}
        else:
            t_llm_0 = time.perf_counter()
            llm_response = self.llm_client.generate(
                system_prompt=system_prompt,
                user_prompt=user_prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                provider_override=provider,
                model_override=model,
            )
            llm_latency_ms = round((time.perf_counter() - t_llm_0) * 1000.0, 2)

            if llm_response.success:
                answer_text = llm_response.content
                active_provider = llm_response.provider
                active_model = llm_response.model
                token_usage = llm_response.usage.to_dict()
            else:
                # Graceful degradation to grounded extractive fallback
                is_fallback = True
                fallback_reason = llm_response.error or "LLM generation failed."
                logger.warning(f"LLM synthesis failed ({fallback_reason}). Activating grounded extractive fallback.")
                answer_text = self.prompt_builder.generate_grounded_extractive_fallback(
                    clean_query, retrieved_results, reason=fallback_reason
                )
                active_provider = f"{llm_response.provider}_fallback"
                active_model = llm_response.model
                token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        # Format retrieved judgment cards for UI and API consumption
        formatted_judgments = []
        for r in retrieved_results:
            formatted_judgments.append({
                "rank": r.get("rank"),
                "document_key": r.get("document_key") or r.get("case_id"),
                "case_name": r.get("case_name") or r.get("title"),
                "citation": r.get("citation"),
                "year": r.get("judgment_year"),
                "bench": r.get("judge"),
                "rrf_score": round(float(r.get("rrf_score", 0.0)), 6),
                "bm25_rank": r.get("bm25_rank"),
                "semantic_rank": r.get("semantic_rank"),
                "evidence_snippet": r.get("evidence_chunk_snippet") or r.get("chunk_text") or "",
                "page_range": f"{r.get('page_start')}–{r.get('page_end')}" if r.get("page_start") else "N/A",
                "source_pdf_path": r.get("source_pdf_path"),
            })

        return {
            "success": True,
            "query": clean_query,
            "llm_answer": answer_text,
            "is_fallback": is_fallback,
            "fallback_reason": fallback_reason,
            "provider": active_provider,
            "model": active_model,
            "retrieved_judgments": formatted_judgments,
            "total_retrieved": len(formatted_judgments),
            "telemetry": {
                "retrieval_latency_ms": retrieval_latency_ms,
                "llm_latency_ms": llm_latency_ms,
                "total_latency_ms": total_latency_ms,
                "token_usage": token_usage,
            },
            "status_message": "Success" if not is_fallback else f"Fallback: {fallback_reason}",
        }
