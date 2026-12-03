"""
app/routers/retrieval.py - NLP Retrieval (All 7 Methods), Async LLM Jobs, and Comparison Endpoints.
"""

import time
from typing import Any, Dict, Optional

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field

from app.services import engine
from src.retrieval.multilingual import translate_legal_text
from src.retrieval.temporal_and_enrichment import (
    extract_statutes_and_sections,
    format_enriched_judgment,
    is_prior_or_same_date,
    parse_legal_date,
)

router = APIRouter(prefix="/api", tags=["Precedent Retrieval & Comparison"])

SUPPORTED_NLP_METHODS = {
    "bow",
    "tfidf",
    "bm25",
    "sbert",
    "rrf",
    "supervised_reranker",
    "rr_entity_hybrid",
}


class NLPSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=3000)
    method: str = Field(
        "rr_entity_hybrid",
        description="One of: bow, tfidf, bm25, sbert, rrf, supervised_reranker, rr_entity_hybrid",
    )
    top_k: int = Field(5, ge=1, le=20)
    query_date: Optional[str] = Field(None, description="Optional ISO or DD-MM-YYYY date to prevent future judgments")
    ablation: str = Field("full", pattern="^(full|rr_only|entity_only|baseline_rrf)$")
    source_lang: Optional[str] = Field("en", pattern="^(en|hi|es)$")


class CompareSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=3000)
    nlp_method: str = Field("rr_entity_hybrid")
    top_k: int = Field(5, ge=1, le=15)
    query_date: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    force_fallback: bool = False
    source_lang: Optional[str] = Field("en", pattern="^(en|hi|es)$")


class AsyncLLMJobRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=3000)
    top_k: int = Field(5, ge=1, le=15)
    query_date: Optional[str] = None
    provider: Optional[str] = None
    model: Optional[str] = None
    force_fallback: bool = False
    timeout_seconds: int = Field(60, ge=5, le=180)
    source_lang: Optional[str] = Field("en", pattern="^(en|hi|es)$")


def _run_nlp_method(
    query: str,
    method: str,
    top_k: int,
    query_date: Optional[str] = None,
    ablation: str = "full",
) -> list[Dict[str, Any]]:
    if method not in SUPPORTED_NLP_METHODS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported NLP method '{method}'. Supported: {sorted(SUPPORTED_NLP_METHODS)}",
        )

    q_signals = extract_statutes_and_sections(query)
    max_date = parse_legal_date(query_date) if query_date else None

    if method in ("bow", "tfidf"):
        ret = engine.get_lexical_retriever(method)
        return ret.retrieve(query, top_k=top_k, query_date=query_date)

    hybrid = engine.explainer.retriever
    fetch_depth = top_k * 3 if max_date else top_k

    if method == "bm25":
        raw = hybrid.bm25.retrieve(query, top_k=fetch_depth, mode="chunk", diversify=True)
    elif method == "sbert":
        raw = hybrid.semantic.retrieve(query, top_k=fetch_depth, mode="chunk", diversify=True, min_similarity=None)
    elif method == "rrf":
        raw = hybrid.retrieve(query, top_k=fetch_depth, mode="chunk", diversify=True, min_similarity=None)
    elif method == "supervised_reranker":
        if engine.supervised_reranker is None:
            raise HTTPException(status_code=503, detail="Supervised reranker checkpoint not loaded.")
        return engine.supervised_reranker.retrieve(query, top_k=top_k, query_date=query_date)
    else:  # rr_entity_hybrid
        return engine.rr_entity_retriever.retrieve(query, top_k=top_k, query_date=query_date, ablation=ablation)

    # Filter temporally and enrich for bm25 / sbert / rrf
    filtered = [
        r for r in raw
        if is_prior_or_same_date(r.get("decision_date"), r.get("judgment_year"), max_date)
    ][:top_k]
    return [
        format_enriched_judgment(
            base_result=r,
            query_signals=q_signals,
            score=float(r.get("rrf_score") or r.get("score") or 0.0),
            score_breakdown={"score": round(float(r.get("rrf_score") or r.get("score") or 0.0), 6)},
        )
        for r in filtered
    ]


@router.post("/nlp/search")
async def nlp_precedent_search(req: NLPSearchRequest):
    """
    Execute deterministic LLM-free precedent retrieval using any of the 7 NLP methods.
    """
    if not engine.initialized:
        raise HTTPException(status_code=503, detail="Engine initializing.")
    clean_q = req.query.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    llm_client = getattr(engine.llm_pipeline, "client", None) if engine.llm_pipeline else None
    t_info = translate_legal_text(clean_q, target_lang="en", source_lang=req.source_lang, llm_client=llm_client)
    retrieval_q = t_info["translated_text"] or clean_q

    cache_key = f"nlp:{req.method}:{req.ablation}:{req.top_k}:{req.query_date}:{req.source_lang}:{retrieval_q}"
    cached = engine.cache.get(cache_key)
    if cached is not None:
        return {**cached, "cached": True}

    t0 = time.perf_counter()
    results = _run_nlp_method(retrieval_q, req.method, req.top_k, req.query_date, req.ablation)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    payload = {
        "success": True,
        "query": retrieval_q,
        "original_query": clean_q,
        "translated_query": retrieval_q,
        "source_lang": t_info["source_lang"],
        "translation_used": t_info["translation_used"],
        "translation_mode": t_info["translation_mode"],
        "translation_disclaimer": t_info["disclaimer"],
        "method": req.method,
        "ablation": req.ablation if req.method == "rr_entity_hybrid" else None,
        "query_date_filter": req.query_date,
        "total_results": len(results),
        "latency_ms": latency_ms,
        "llm_used": False,
        "results": results,
        "cached": False,
    }
    engine.cache.set(cache_key, payload)
    return payload


@router.post("/compare")
async def compare_nlp_and_llm(req: CompareSearchRequest):
    """
    Side-by-side comparison of independent NLP retrieval vs. 3-stage LLM precedent retrieval.
    """
    if not engine.initialized:
        raise HTTPException(status_code=503, detail="Engine initializing.")
    clean_q = req.query.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    llm_client = getattr(engine.llm_pipeline, "client", None) if engine.llm_pipeline else None
    t_info = translate_legal_text(clean_q, target_lang="en", source_lang=req.source_lang, llm_client=llm_client)
    retrieval_q = t_info["translated_text"] or clean_q

    t_nlp0 = time.perf_counter()
    nlp_results = _run_nlp_method(retrieval_q, req.nlp_method, req.top_k, req.query_date)
    nlp_latency_ms = round((time.perf_counter() - t_nlp0) * 1000.0, 2)

    llm_out = engine.llm_pipeline.retrieve_precedents(
        query=retrieval_q,
        top_k=req.top_k,
        query_date=req.query_date,
        provider=req.provider,
        model=req.model,
        force_fallback=req.force_fallback,
    )
    engine.record_llm_execution(retrieval_q, llm_out)

    nlp_keys = [r["document_key"] for r in nlp_results]
    llm_keys = [r["document_key"] for r in llm_out.get("precedents", [])]
    shared = sorted(list(set(nlp_keys) & set(llm_keys)))
    jaccard = round(len(shared) / max(1, len(set(nlp_keys) | set(llm_keys))), 4)

    return {
        "success": True,
        "query": retrieval_q,
        "original_query": clean_q,
        "translated_query": retrieval_q,
        "source_lang": t_info["source_lang"],
        "translation_used": t_info["translation_used"],
        "translation_mode": t_info["translation_mode"],
        "translation_disclaimer": t_info["disclaimer"],
        "query_date_filter": req.query_date,
        "top_k": req.top_k,
        "nlp": {
            "method": req.nlp_method,
            "latency_ms": nlp_latency_ms,
            "total_results": len(nlp_results),
            "results": nlp_results,
        },
        "llm": {
            "execution_mode": llm_out.get("execution_mode"),
            "is_fallback": llm_out.get("is_fallback"),
            "fallback_reason": llm_out.get("fallback_reason"),
            "provider": llm_out.get("provider"),
            "model": llm_out.get("model"),
            "extracted_analysis": llm_out.get("extracted_analysis"),
            "hallucinated_keys_rejected": llm_out.get("hallucinated_keys_rejected", []),
            "telemetry": llm_out.get("telemetry"),
            "results": llm_out.get("precedents", []),
        },
        "comparison": {
            "shared_document_keys": shared,
            "jaccard_overlap": jaccard,
        },
    }


@router.post("/llm/jobs")
async def create_async_llm_job(req: AsyncLLMJobRequest):
    """Submit an asynchronous 3-stage LLM precedent retrieval job."""
    if not engine.initialized or engine.llm_pipeline is None:
        raise HTTPException(status_code=503, detail="LLM pipeline initializing.")
    clean_q = req.query.strip()
    if not clean_q:
        raise HTTPException(status_code=400, detail="Query cannot be empty.")

    llm_client = getattr(engine.llm_pipeline, "client", None) if engine.llm_pipeline else None
    t_info = translate_legal_text(clean_q, target_lang="en", source_lang=req.source_lang, llm_client=llm_client)
    retrieval_q = t_info["translated_text"] or clean_q

    job_id = engine.submit_llm_job(
        query=retrieval_q,
        top_k=req.top_k,
        query_date=req.query_date,
        provider=req.provider,
        model=req.model,
        force_fallback=req.force_fallback,
        timeout_seconds=req.timeout_seconds,
    )
    return {
        "job_id": job_id,
        "status": "queued",
        "poll_url": f"/api/llm/jobs/{job_id}",
        "original_query": clean_q,
        "translated_query": retrieval_q,
        "translation_used": t_info["translation_used"],
        "translation_mode": t_info["translation_mode"],
        "translation_disclaimer": t_info["disclaimer"],
    }


@router.get("/llm/jobs/{job_id}")
async def get_async_llm_job(job_id: str):
    """Poll status, progress percentage, and final results of an async LLM job."""
    job = engine.get_llm_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job '{job_id}' not found.")
    return job


@router.get("/llm/history")
async def get_llm_execution_history(limit: int = 50):
    """Return recorded per-query LLM execution statuses (live vs partial vs fallback)."""
    import json
    import os

    if not os.path.exists(engine.llm_history_path):
        return {"total": 0, "summary": {"live_llm": 0, "partial_live_with_fallback": 0, "offline_fallback": 0}, "records": []}

    records = []
    with open(engine.llm_history_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass

    summary = {
        "live_llm": sum(1 for r in records if r.get("execution_mode") == "live_llm"),
        "partial_live_with_fallback": sum(1 for r in records if r.get("execution_mode") == "partial_live_with_fallback"),
        "offline_fallback": sum(1 for r in records if r.get("execution_mode") == "offline_fallback"),
    }
    return {"total": len(records), "summary": summary, "records": records[-limit:][::-1]}
