"""
src/llm/pipeline.py - Independent LLM-Based Precedent Retrieval & Synthesis Pipeline for LawLingo.

Independent of the trained NLP reranker and rhetorical-role hybrid pipeline:
1. Stage 1 (LLM Query Analysis): Extracts facts, legal issues, statutes, and contextual search queries.
2. Stage 2 (Corpus Discovery): Discovers candidate judgments from the 2,488-judgment corpus
   and validates every candidate against source_lookup.parquet + temporal constraints.
3. Stage 3 (LLM Relevance Assessment & Reranking): Scores and reranks validated candidates with
   explicit relevance reasoning, rejecting any hallucinated judgments or citations.
4. Stage 4 (Grounded Synthesis): Generates evidence-grounded answer with citation validation.

Clearly distinguishes live LLM execution ('live_llm') from offline fallback ('offline_fallback').
"""

import json
import logging
import re
import time
from typing import Any, Dict, List, Optional

from src.llm.client import LLMClient, LLMResponse
from src.llm.corpus_validator import CorpusValidator
from src.llm.prompt_builder import LegalPromptBuilder
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.temporal_and_enrichment import (
    extract_legal_issues_from_text,
    extract_statutes_and_sections,
)

logger = logging.getLogger("LawLingo.LLMPipeline")


def _parse_json_from_llm(text: str) -> Any:
    """Safely extracts JSON object or array from an LLM response (handles markdown code fences)."""
    if not text:
        return None
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        return json.loads(cleaned)
    except Exception:
        return None


class LLMSearchPipeline:
    """
    Independent LLM-driven precedent discovery, reranking, and grounded synthesis pipeline.
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        llm_client: Optional[LLMClient] = None,
        prompt_builder: Optional[LegalPromptBuilder] = None,
        corpus_validator: Optional[CorpusValidator] = None,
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
        self.corpus_validator = corpus_validator or CorpusValidator()

    @staticmethod
    def _accumulate_usage(total: Dict[str, int], resp: Optional[LLMResponse]) -> None:
        if resp is not None and resp.success:
            total["prompt_tokens"] += resp.usage.prompt_tokens
            total["completion_tokens"] += resp.usage.completion_tokens
            total["total_tokens"] += resp.usage.total_tokens

    def _deterministic_query_analysis(self, query: str) -> Dict[str, Any]:
        signals = extract_statutes_and_sections(query)
        issues = extract_legal_issues_from_text(query, max_issues=2)
        return {
            "facts": [query[:250]],
            "legal_issues": issues,
            "statutes": sorted(list(signals["statutes"] | signals["sections"])),
            "search_queries": [query],
        }

    def retrieve_precedents(
        self,
        query: str,
        top_k: int = 5,
        candidate_depth: int = 20,
        query_date: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        temperature: float = 0.1,
        force_fallback: bool = False,
    ) -> Dict[str, Any]:
        """
        Execute independent 3-stage LLM precedent retrieval (Query Extraction -> Discovery -> LLM Rerank).
        """
        t_start = time.perf_counter()
        clean_query = (query or "").strip()
        if not clean_query:
            return {
                "success": False,
                "error": "Query cannot be empty.",
                "execution_mode": "offline_fallback",
                "is_fallback": True,
                "extracted_analysis": {},
                "precedents": [],
                "telemetry": {"total_latency_ms": 0.0},
            }

        if self.retriever is None:
            self.retriever = HybridRetriever.load()

        token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        is_fallback = force_fallback
        fallback_reason = "Manual offline fallback requested." if force_fallback else None
        active_provider = "offline_fallback"
        active_model = "deterministic"

        # ── Stage 1: LLM Query & Legal Structure Extraction ───────────────────
        t_ext0 = time.perf_counter()
        extracted_analysis = self._deterministic_query_analysis(clean_query)
        if not force_fallback:
            ext_prompt = self.prompt_builder.build_query_extraction_prompt(clean_query)
            ext_resp = self.llm_client.generate(
                system_prompt="You are a legal query analyzer. Return ONLY valid JSON.",
                user_prompt=ext_prompt,
                temperature=0.0,
                max_tokens=400,
                provider_override=provider,
                model_override=model,
            )
            self._accumulate_usage(token_usage, ext_resp)
            if ext_resp.success:
                active_provider = ext_resp.provider
                active_model = ext_resp.model
                parsed = _parse_json_from_llm(ext_resp.content)
                if isinstance(parsed, dict):
                    extracted_analysis = {
                        "facts": parsed.get("facts") or extracted_analysis["facts"],
                        "legal_issues": parsed.get("legal_issues") or extracted_analysis["legal_issues"],
                        "statutes": parsed.get("statutes") or extracted_analysis["statutes"],
                        "search_queries": parsed.get("search_queries") or [clean_query],
                    }
            else:
                is_fallback = True
                fallback_reason = ext_resp.error or "LLM unavailable"
                active_provider = f"{ext_resp.provider}_fallback"
                active_model = ext_resp.model
        extraction_latency_ms = round((time.perf_counter() - t_ext0) * 1000.0, 2)

        # ── Stage 2: Independent Corpus Candidate Discovery + Validation ───────
        t_disc0 = time.perf_counter()
        queries_to_run = [clean_query]
        for sq in extracted_analysis.get("search_queries", [])[:2]:
            if isinstance(sq, str) and sq.strip() and sq.strip() != clean_query:
                queries_to_run.append(sq.strip())

        raw_pool: List[Dict[str, Any]] = []
        per_q_depth = max(candidate_depth, top_k * 3)
        for q_str in queries_to_run:
            hits = self.retriever.retrieve(
                query=q_str,
                top_k=per_q_depth,
                mode="chunk",
                candidate_depth=per_q_depth * 2,
                diversify=True,
                max_per_case=1,
                min_similarity=None,
            )
            raw_pool.extend(hits)

        validated_pool = self.corpus_validator.validate_and_filter_candidates(
            raw_pool, query_date=query_date
        )[:candidate_depth]
        discovery_latency_ms = round((time.perf_counter() - t_disc0) * 1000.0, 2)

        # ── Stage 3: LLM Relevance Assessment & Reranking ─────────────────────
        t_rr0 = time.perf_counter()
        reranked_map: Dict[str, Dict[str, Any]] = {}
        hallucinated_keys_rejected: List[str] = []

        if validated_pool and not is_fallback:
            rerank_prompt = self.prompt_builder.build_rerank_prompt(
                clean_query, extracted_analysis, validated_pool
            )
            rr_resp = self.llm_client.generate(
                system_prompt="You are a Supreme Court legal relevance assessor. Return ONLY valid JSON.",
                user_prompt=rerank_prompt,
                temperature=temperature,
                max_tokens=900,
                provider_override=provider,
                model_override=model,
            )
            self._accumulate_usage(token_usage, rr_resp)
            if rr_resp.success:
                parsed_rr = _parse_json_from_llm(rr_resp.content)
                valid_dkeys = {c["document_key"] for c in validated_pool}
                if isinstance(parsed_rr, list):
                    for item in parsed_rr:
                        if not isinstance(item, dict):
                            continue
                        dk = str(item.get("document_key") or "").strip()
                        if dk not in valid_dkeys:
                            if dk:
                                hallucinated_keys_rejected.append(dk)
                            continue
                        try:
                            sc = float(item.get("relevance_score", 0.0))
                        except (TypeError, ValueError):
                            sc = 0.0
                        reranked_map[dk] = {
                            "relevance_score": sc,
                            "relevance_reasoning": str(item.get("relevance_reasoning") or ""),
                        }
            else:
                is_fallback = True
                fallback_reason = rr_resp.error or fallback_reason

        # Order candidates: LLM score if live rerank succeeded, else corpus discovery order
        scored_list = []
        for idx, cand in enumerate(validated_pool):
            dk = cand["document_key"]
            if dk in reranked_map:
                sc = reranked_map[dk]["relevance_score"]
                reason = reranked_map[dk]["relevance_reasoning"]
            else:
                sc = round(float(cand.get("rrf_score") or cand.get("score") or 0.0), 6)
                reason = (
                    "Offline fallback: ranked by unassisted corpus discovery (no live LLM reranking)."
                    if is_fallback
                    else "Candidate from corpus discovery."
                )
            scored_list.append((sc, -idx, cand, reason))

        scored_list.sort(key=lambda x: (-x[0], x[1]))

        precedents = []
        for rank_idx, (sc, _, cand, reason) in enumerate(scored_list[:top_k], start=1):
            snippet = cand.get("snippet") or cand.get("evidence_chunk_snippet") or cand.get("chunk_text") or ""
            precedents.append({
                "rank": rank_idx,
                "document_key": cand["document_key"],
                "case_name": cand["case_name"],
                "citation": cand["citation"],
                "decision_date": cand.get("decision_date", ""),
                "judgment_year": cand.get("judgment_year"),
                "bench": cand.get("judge"),
                "relevance_score": sc,
                "relevance_reasoning": reason,
                "supporting_passages": [
                    {
                        "chunk_id": cand.get("chunk_id"),
                        "page_start": cand.get("page_start"),
                        "page_end": cand.get("page_end"),
                        "excerpt": snippet,
                    }
                ],
                "source_references": {
                    "source_pdf_path": cand.get("source_pdf_path"),
                    "page_start": cand.get("page_start"),
                    "page_end": cand.get("page_end"),
                },
                "corpus_verified": True,
            })

        rerank_latency_ms = round((time.perf_counter() - t_rr0) * 1000.0, 2)
        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        return {
            "success": True,
            "query": clean_query,
            "execution_mode": "offline_fallback" if is_fallback else "live_llm",
            "is_fallback": is_fallback,
            "fallback_reason": fallback_reason,
            "provider": active_provider,
            "model": active_model,
            "extracted_analysis": extracted_analysis,
            "precedents": precedents,
            "hallucinated_keys_rejected": hallucinated_keys_rejected,
            "telemetry": {
                "extraction_latency_ms": extraction_latency_ms,
                "discovery_latency_ms": discovery_latency_ms,
                "rerank_latency_ms": rerank_latency_ms,
                "total_latency_ms": total_latency_ms,
                "token_usage": token_usage,
            },
        }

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
        query_date: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Executes corpus retrieval (with corpus validation & temporal filtering) followed by grounded LLM synthesis.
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

        if self.retriever is None:
            self.retriever = HybridRetriever.load()

        t_retrieval_0 = time.perf_counter()
        raw_results = self.retriever.retrieve(
            query=clean_query,
            top_k=max(top_k * 2, top_k),
            mode=mode,
        )
        retrieved_results = self.corpus_validator.validate_and_filter_candidates(
            raw_results, query_date=query_date
        )[:top_k]
        retrieval_latency_ms = round((time.perf_counter() - t_retrieval_0) * 1000.0, 2)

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
                "execution_mode": "offline_fallback",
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

        user_prompt = self.prompt_builder.build_user_prompt(clean_query, retrieved_results)
        system_prompt = self.prompt_builder.system_prompt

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
            token_usage = {
                "prompt_tokens": len(user_prompt.split()),
                "completion_tokens": len(answer_text.split()),
                "total_tokens": len(user_prompt.split()) + len(answer_text.split()),
            }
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
                is_fallback = True
                fallback_reason = llm_response.error or "LLM generation failed."
                logger.warning(f"LLM synthesis failed ({fallback_reason}). Activating grounded extractive fallback.")
                answer_text = self.prompt_builder.generate_grounded_extractive_fallback(
                    clean_query, retrieved_results, reason=fallback_reason
                )
                active_provider = f"{llm_response.provider}_fallback"
                active_model = llm_response.model
                token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

        citation_validation = self.corpus_validator.validate_answer_citations(answer_text, retrieved_results)
        total_latency_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        formatted_judgments = []
        for r in retrieved_results:
            formatted_judgments.append({
                "rank": r.get("rank"),
                "document_key": r.get("document_key") or r.get("case_id"),
                "case_name": r.get("case_name") or r.get("title"),
                "citation": r.get("citation"),
                "year": r.get("judgment_year"),
                "decision_date": r.get("decision_date"),
                "bench": r.get("judge"),
                "rrf_score": round(float(r.get("rrf_score", 0.0)), 6),
                "bm25_rank": r.get("bm25_rank"),
                "semantic_rank": r.get("semantic_rank"),
                "evidence_snippet": r.get("evidence_chunk_snippet") or r.get("snippet") or r.get("chunk_text") or "",
                "page_range": f"{r.get('page_start')}–{r.get('page_end')}" if r.get("page_start") else "N/A",
                "source_pdf_path": r.get("source_pdf_path"),
                "corpus_verified": r.get("corpus_verified", True),
            })

        return {
            "success": True,
            "query": clean_query,
            "llm_answer": answer_text,
            "execution_mode": "offline_fallback" if is_fallback else "live_llm",
            "is_fallback": is_fallback,
            "fallback_reason": fallback_reason,
            "provider": active_provider,
            "model": active_model,
            "retrieved_judgments": formatted_judgments,
            "total_retrieved": len(formatted_judgments),
            "citation_validation": citation_validation,
            "telemetry": {
                "retrieval_latency_ms": retrieval_latency_ms,
                "llm_latency_ms": llm_latency_ms,
                "total_latency_ms": total_latency_ms,
                "token_usage": token_usage,
            },
            "status_message": "Success" if not is_fallback else f"Fallback: {fallback_reason}",
        }
