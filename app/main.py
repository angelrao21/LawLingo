"""
app/main.py - Production FastAPI Backend for LawLingo.

Integrates:
- Hybrid Legal Retrieval (BM25 + Semantic via Reciprocal Rank Fusion)
- InLegalBERT LegalNER (Token Classification for 8 Entity Classes)
- InLegalBERT Rhetorical Role Classification (7 Discourse Roles)
- Deterministic Citation Extraction & Precedent Network Resolution
- Explainable Search Engine & Inter-Case Citation Graph
"""

import os
import sys
import time
import logging
from contextlib import asynccontextmanager
from typing import List, Dict, Any, Optional

from fastapi import FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

# Ensure LawLingo root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from app.services import engine
from app.routers import analysis, assistant, metadata, retrieval
from src.explainability.search_explainer import SearchExplainer
from src.intelligence.legal_intelligence_service import LegalIntelligenceService
from src.llm import LLMSearchPipeline, LLMProviderConfig

logger = logging.getLogger("LawLingo.API")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

# Global singleton engine references
app_state: Dict[str, Any] = {
    "explainer": None,
    "intelligence_service": None,
    "llm_pipeline": None,
    "initialized": False,
    "init_error": None,
}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan context manager: pre-loads retriever, indexes, and neural pipelines.
    """
    logger.info("Initializing LawLingo Engine on server startup...")
    t0 = time.perf_counter()
    engine.initialize()
    app_state["explainer"] = engine.explainer
    app_state["intelligence_service"] = engine.intelligence_service
    app_state["llm_pipeline"] = engine.llm_pipeline
    app_state["initialized"] = engine.initialized
    app_state["init_error"] = engine.init_error
    if engine.initialized:
        elapsed = round(time.perf_counter() - t0, 2)
        logger.info(f"LawLingo Engine & LLM Pipeline loaded successfully in {elapsed}s.")
    yield
    logger.info("LawLingo Engine shutting down.")


app = FastAPI(
    title="LawLingo API — Legal Document Intelligence",
    description="Intelligent Indian Supreme Court Search Engine powered by BM25, Semantic Embeddings, LegalNER, and Rhetorical Roles.",
    version="2.0.0",
    lifespan=lifespan,
)

# Enable CORS for frontend clients
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request & Response Models ────────────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000, description="Legal query or natural language case description")
    top_k: int = Field(5, ge=1, le=20, description="Number of judgments to retrieve (default: 5)")
    mode: str = Field("document", pattern="^(document|chunk)$", description="Retrieval granularity")


class LLMSearchRequest(BaseModel):
    query: str = Field(..., min_length=2, max_length=1000, description="Legal query or natural language question")
    top_k: int = Field(5, ge=1, le=15, description="Number of judgments to retrieve and synthesize (default: 5)")
    mode: str = Field("document", pattern="^(document|chunk)$", description="Retrieval granularity: 'document' or 'chunk'")
    provider: Optional[str] = Field(None, description="LLM provider: 'gemini', 'openai', 'groq', 'anthropic', 'custom'")
    model: Optional[str] = Field(None, description="Optional model override")
    temperature: float = Field(0.1, ge=0.0, le=1.0, description="Generation temperature (default: 0.1 for high precision)")
    force_fallback: bool = Field(False, description="Force grounded extractive synthesis without external API call")


class SampleQuery(BaseModel):
    title: str
    query: str
    category: str


# ── API Endpoints ────────────────────────────────────────────────────────────

@app.get("/api/health")
async def health_check():
    """
    System health and index status.
    """
    is_ready = app_state["initialized"] and app_state["explainer"] is not None
    return {
        "status": "healthy" if is_ready else "initializing_or_degraded",
        "initialized": is_ready,
        "error": app_state["init_error"],
        "corpus": {
            "jurisdiction": "Supreme Court of India",
            "judgment_count": 2488,
            "chunk_count": 70711,
            "years_covered": [2023, 2024, 2025],
        },
        "models": {
            "legal_ner": "sentence-transformers/all-MiniLM-L6-v2 (Local Token Classification; Colab GPU: law-ai/InLegalBERT)",
            "rhetorical_roles": "sentence-transformers/all-MiniLM-L6-v2 (Local Sequence Classification; Colab GPU: law-ai/InLegalBERT)",
            "semantic_retriever": "sentence-transformers/all-MiniLM-L6-v2 (384-dim)",
            "lexical_retriever": "BM25Okapi (k1=1.5, b=0.75) + BoW + TF-IDF",
            "rank_fusion": "Reciprocal Rank Fusion (k=60)",
            "supervised_reranker": "LogisticRegression (StandardScaler, 7 features)",
            "innovation_retriever": "Rhetorical-Role-Aware & Legal-Entity-Enhanced Hybrid",
        },
        "engine_architecture": "Parallel Architecture: 1) Deterministic Explainable NLP & 2) Grounded LLM Synthesis",
        "llm_pipeline": {
            "ready": app_state["llm_pipeline"] is not None,
            "default_provider": LLMProviderConfig.get_default_provider(),
            "configured_providers": LLMProviderConfig.detect_available_providers(),
        },
    }


@app.get("/api/sample-queries", response_model=List[SampleQuery])
async def get_sample_queries():
    """
    Returns curated sample queries representing key areas of Indian jurisprudence.
    """
    return [
        SampleQuery(
            title="Anticipatory Bail & Liberty",
            query="anticipatory bail and personal liberty under Article 21",
            category="Criminal Procedure & Constitutional Law",
        ),
        SampleQuery(
            title="Section 498A Matrimonial Settlement",
            query="Section 498A IPC cruelty and quashing after matrimonial dispute settlement",
            category="Penal Law & Family Disputes",
        ),
        SampleQuery(
            title="Quashing of Criminal FIR",
            query="quashing of criminal proceedings and FIR under Section 482 CrPC",
            category="Criminal Procedure",
        ),
        SampleQuery(
            title="PMLA Bail Guidelines",
            query="twin conditions for grant of bail under Section 45 of Prevention of Money Laundering Act PMLA",
            category="Financial Crimes & Special Statutes",
        ),
        SampleQuery(
            title="Appointment of Arbitrator",
            query="appointment of sole arbitrator under Section 11 of Arbitration and Conciliation Act",
            category="Commercial & Arbitration Law",
        ),
    ]


@app.post("/api/search")
async def search_legal_corpus(req: SearchRequest):
    """
    Executes real hybrid retrieval (BM25 + Semantic via RRF) and enriches results
    with LegalNER, Rhetorical Roles, Citation Intelligence, and Evidence-backed Explainability.
    """
    explainer: Optional[SearchExplainer] = app_state["explainer"]
    if not explainer:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LawLingo Engine is still initializing. Please retry in a few seconds.",
        )

    clean_query = req.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty or contain only whitespace.",
        )

    t0 = time.perf_counter()
    try:
        response = explainer.explain_search(
            query=clean_query,
            top_k=req.top_k,
            mode=req.mode,
        )
        total_time_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        data = response.to_dict()
        data["execution_profile_ms"]["api_total_ms"] = total_time_ms
        return data

    except Exception as e:
        logger.error(f"Search execution failed for query '{clean_query}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Search pipeline encountered an error: {str(e)}",
        )


# ── Parallel LLM-Based Legal Search Endpoints ───────────────────────────────

@app.get("/api/llm/status")
async def get_llm_status():
    """
    Returns the operational status of the parallel LLM search pipeline,
    including detected environment API keys and active provider configurations.
    """
    is_ready = app_state["initialized"] and app_state["llm_pipeline"] is not None
    detected = LLMProviderConfig.detect_available_providers()
    default_provider = LLMProviderConfig.get_default_provider()

    return {
        "status": "ready" if is_ready else "initializing",
        "active_default_provider": default_provider,
        "active_default_model": LLMProviderConfig.DEFAULT_MODELS.get(default_provider, "default-model"),
        "provider_configurations": detected,
        "supported_providers": ["gemini", "openai", "groq", "anthropic", "custom"],
        "pipeline_architecture": "Hybrid Retrieval (BM25 + Semantic via RRF) + Grounded LLM Context Synthesis",
    }


@app.post("/api/llm/search")
async def search_legal_llm(req: LLMSearchRequest):
    """
    Executes hybrid retrieval over Supreme Court judgments and synthesizes a
    grounded, anti-hallucination legal answer using the configured LLM provider.
    Gracefully falls back to extractive synthesis if API keys are missing or offline.
    """
    llm_pipeline: Optional[LLMSearchPipeline] = app_state["llm_pipeline"]
    if not llm_pipeline:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="LLM Search Pipeline is still initializing. Please retry in a few seconds.",
        )

    clean_query = req.query.strip()
    if not clean_query:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Query cannot be empty or contain only whitespace.",
        )

    try:
        result = llm_pipeline.search_and_answer(
            query=clean_query,
            top_k=req.top_k,
            mode=req.mode,
            provider=req.provider,
            model=req.model,
            temperature=req.temperature,
            force_fallback=req.force_fallback,
        )
        engine.record_llm_execution(clean_query, result)
        return result

    except Exception as e:
        logger.error(f"LLM Search failed for query '{clean_query}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"LLM Search pipeline encountered an error: {str(e)}",
        )


@app.get("/api/judgment/{case_id}")
async def get_judgment_details(case_id: str):
    """
    Retrieves full judgment details, metadata, and canonical text from the corpus on disk.
    """
    service: Optional[LegalIntelligenceService] = app_state["intelligence_service"]
    if not service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service initializing.",
        )

    clean_id = case_id.strip()
    text = service.load_judgment_text(clean_id)
    if not text:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Judgment with ID '{clean_id}' was not found in the 2023-2025 corpus.",
        )

    # Lookup basic metadata if available
    metadata = {}
    if service.retriever and hasattr(service.retriever, "source_lookup"):
        try:
            row = service.retriever.source_lookup.get(clean_id)
            if row:
                metadata = row if isinstance(row, dict) else row.to_dict()
        except Exception:
            pass

    year = clean_id.split("_")[0] if "_" in clean_id else "Unknown"

    return {
        "document_key": clean_id,
        "case_name": metadata.get("case_name") or metadata.get("case_title") or clean_id,
        "year": year,
        "court": "Supreme Court of India",
        "citation": metadata.get("citation") or f"[{year}] INSC {clean_id}",
        "bench": metadata.get("bench") or metadata.get("coram") or "Supreme Court Bench",
        "total_characters": len(text),
        "total_words": len(text.split()),
        "provenance_path": f"data/processed/preprocessed/{year}/{clean_id}_FINAL_PREPROCESSED.txt",
        "full_text": text,
    }


@app.get("/api/judgment/{case_id}/citations")
async def get_judgment_citations(case_id: str):
    """
    Extracts and resolves all precedent citations within the specified judgment.
    """
    service: Optional[LegalIntelligenceService] = app_state["intelligence_service"]
    if not service:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service initializing.",
        )

    clean_id = case_id.strip()
    text = service.load_judgment_text(clean_id)
    if not text:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Judgment with ID '{clean_id}' not found.",
        )

    try:
        cit_res = service.citation_module.extract_and_resolve_citations(text=text, source_document_key=clean_id)
        return {
            "document_key": clean_id,
            "total_citations": cit_res.get("total_case_citations", cit_res.get("total_citations_count", 0)),
            "resolved_intra_corpus": cit_res.get("resolved_citations", []),
            "external_precedents": cit_res.get("unresolved_external_citations", []),
            "ambiguous_citations": cit_res.get("ambiguous_citations", []),
            "directed_edges": cit_res.get("directed_edges", []),
            "doctrinal_caveat": (
                "Citations indicate judicial reference or precedent consideration. A citation reference "
                "does not independently establish legal relevance to the query without substantive ratio analysis."
            ),
        }
    except Exception as e:
        logger.error(f"Citation extraction failed for '{clean_id}': {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to extract citations: {str(e)}",
        )


app.include_router(retrieval.router)
app.include_router(analysis.router)
app.include_router(metadata.router)
app.include_router(assistant.router)

# Mount static files for frontend build if available
frontend_dist = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "frontend", "dist"))
if os.path.exists(frontend_dist):
    from fastapi.staticfiles import StaticFiles
    logger.info(f"Serving compiled React frontend from: {frontend_dist}")
    app.mount("/", StaticFiles(directory=frontend_dist, html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=False)
