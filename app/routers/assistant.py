"""
app/routers/assistant.py - Conversational Legal AI Workspace Endpoint.

Integrates intent detection, session isolation, Smart/NLP/LLM/Compare modes,
grounded corpus citations, and multilingual query/summary translation.
"""

import time
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from app.routers.retrieval import _run_nlp_method
from app.services import engine
from src.llm.conversation_engine import detect_query_intent, session_store
from src.retrieval.multilingual import translate_legal_text

router = APIRouter(prefix="/api/assistant", tags=["Conversational Legal AI"])

LEGAL_DISCLAIMER = (
    "Legal-Information Notice: LawLingo retrieves and summarizes historical Supreme Court of India "
    "judgments for academic and research assistance only. Retrieval scores reflect textual and "
    "rhetorical similarity, not probabilities of legal success, and do not constitute legal advice."
)


class AssistantChatRequest(BaseModel):
    session_id: str = Field(..., min_length=2, max_length=128)
    message: str = Field(..., min_length=2, max_length=4000)
    intelligence_mode: str = Field("smart", pattern="^(smart|nlp|llm|compare)$")
    nlp_method: str = Field("rr_entity_hybrid")
    explanation_mode: str = Field("simple", pattern="^(simple|technical)$")
    language: str = Field("en", pattern="^(en|hi|es)$")
    top_k: int = Field(5, ge=1, le=15)
    query_date: Optional[str] = None
    force_fallback: bool = False
    attached_document: Optional[Dict[str, Any]] = None


class AssistantResetRequest(BaseModel):
    session_id: str = Field(..., min_length=2, max_length=128)


def _format_grounded_answer(
    intent: str,
    intelligence_mode: str,
    explanation_mode: str,
    nlp_results: List[Dict[str, Any]],
    llm_out: Optional[Dict[str, Any]],
    citations_info: Optional[Dict[str, Any]],
    active_doc: Optional[Dict[str, Any]],
    query_en: str,
) -> str:
    is_simple = explanation_mode == "simple"

    if intent == "citation_exploration" and citations_info:
        dk = citations_info.get("document_key", "")
        intra = citations_info.get("resolved_intra_corpus", [])
        ext = citations_info.get("external_precedents", [])
        if is_simple:
            return (
                f"Citation check for {dk}: found {len(intra)} intra-corpus Supreme Court links "
                f"and {len(ext)} external precedent references."
            )
        return (
            f"Citation resolution for `{dk}` verified {len(intra)} intra-corpus edges against "
            f"`source_lookup.parquet` and {len(ext)} external reporter citations."
        )

    if intent == "judgment_summarization" and active_doc and active_doc.get("extractive_summary"):
        sents = [s.get("sentence", "") for s in active_doc.get("extractive_summary", [])[:3]]
        prefix = "Key takeaways from your active judgment: " if is_simple else "Role-weighted extractive summary: "
        return prefix + " ".join(sents)

    if intent == "follow_up_clarification" and nlp_results:
        top = nlp_results[0]
        passage = (top.get("supporting_passages") or [{}])[0].get("excerpt") or top.get("snippet") or ""
        if is_simple:
            return (
                f"Based on {top.get('case_name', top.get('document_key'))} ({top.get('decision_date', 'N/A')}), "
                f"the relevant passage states: \"{passage[:320]}...\""
            )
        return (
            f"Follow-up grounded in `{top.get('document_key')}` (role: {top.get('rhetorical_role', 'N/A')}, "
            f"score: {round(float(top.get('score', 0)), 4)}): \"{passage[:360]}...\""
        )

    if llm_out and intelligence_mode == "llm":
        precs = llm_out.get("precedents", [])
        if not precs:
            return "No matching verified precedent was found in the 2,488-judgment corpus for this query."
        top = precs[0]
        mode_note = (
            " (generated via offline fallback because live Gemini quota/key was unavailable)"
            if llm_out.get("is_fallback")
            else " (verified via live Gemini 3-stage pipeline)"
        )
        return (
            f"Top precedent: {top.get('case_name', top.get('document_key'))} ({top.get('decision_date', 'N/A')}){mode_note}. "
            f"{top.get('relevance_reasoning', '')}"
        ).strip()

    if not nlp_results:
        return "No matching verified precedent was found in the 2,488-judgment Supreme Court corpus."

    top = nlp_results[0]
    statutes = ", ".join(top.get("matched_statutes", [])[:3]) or "general statutory principles"
    if is_simple:
        return (
            f"I found {len(nlp_results)} relevant Supreme Court judgments. The closest match is "
            f"{top.get('case_name', top.get('document_key'))} ({top.get('decision_date', 'N/A')}), "
            f"which discusses {statutes}."
        )
    return (
        f"Retrieved {len(nlp_results)} unique corpus judgments via `{nlp_results[0].get('retrieval_method', 'nlp')}` "
        f"for query \"{query_en[:90]}\". Top ranked: `{top.get('document_key')}` "
        f"(relevance signal={round(float(top.get('score', 0)), 4)}, role={top.get('rhetorical_role', 'N/A')}, "
        f"matched={statutes})."
    )


@router.post("/chat")
async def assistant_chat(req: AssistantChatRequest):
    if not engine.initialized:
        raise HTTPException(status_code=503, detail="LawLingo engine is still initializing.")

    clean_msg = req.message.strip()
    if not clean_msg:
        raise HTTPException(status_code=400, detail="Message cannot be empty.")

    t0 = time.perf_counter()
    sess = session_store.get_or_create(req.session_id)
    if req.attached_document:
        session_store.set_document(req.session_id, req.attached_document)

    llm_client = getattr(engine.llm_pipeline, "client", None) if engine.llm_pipeline else None
    t_info = translate_legal_text(clean_msg, target_lang="en", source_lang=req.language, llm_client=llm_client)
    query_en = t_info["translated_text"] or clean_msg

    has_context = len(sess["history"]) > 0 or len(sess["active_cases"]) > 0
    has_doc = sess["active_document"] is not None
    intent = detect_query_intent(query_en, has_context=has_context, has_uploaded_doc=has_doc)

    # Augment follow-ups with active case context when user asks about prior retrieved cases
    effective_query = query_en
    if intent == "follow_up_clarification" and sess["active_cases"] and len(query_en.split()) < 14:
        effective_query = f"{query_en} {' '.join(sess['active_cases'][:2])}"

    nlp_results: List[Dict[str, Any]] = []
    llm_out: Optional[Dict[str, Any]] = None
    citations_info: Optional[Dict[str, Any]] = None
    comparison_info: Optional[Dict[str, Any]] = None

    if intent == "citation_exploration" and sess["active_cases"] and req.intelligence_mode in ("smart", "nlp"):
        target_dk = sess["active_cases"][0]
        try:
            citations_info = engine.intelligence_service.get_case_citations(target_dk)
        except Exception:
            citations_info = None

    if req.intelligence_mode in ("smart", "nlp", "compare"):
        nlp_results = _run_nlp_method(effective_query, req.nlp_method, req.top_k, req.query_date)

    if req.intelligence_mode in ("llm", "compare"):
        llm_out = engine.llm_pipeline.retrieve_precedents(
            query=effective_query,
            top_k=req.top_k,
            query_date=req.query_date,
            force_fallback=req.force_fallback,
        )
        engine.record_llm_execution(effective_query, llm_out)

    if req.intelligence_mode == "compare" and llm_out is not None:
        nlp_keys = [r["document_key"] for r in nlp_results]
        llm_keys = [r["document_key"] for r in llm_out.get("precedents", [])]
        shared = sorted(list(set(nlp_keys) & set(llm_keys)))
        jaccard = round(len(shared) / max(1, len(set(nlp_keys) | set(llm_keys))), 4)
        comparison_info = {"shared_document_keys": shared, "jaccard_overlap": jaccard}

    answer_en = _format_grounded_answer(
        intent=intent,
        intelligence_mode=req.intelligence_mode,
        explanation_mode=req.explanation_mode,
        nlp_results=nlp_results,
        llm_out=llm_out,
        citations_info=citations_info,
        active_doc=sess["active_document"],
        query_en=query_en,
    )

    answer_localized = answer_en
    answer_translation_mode = "none"
    if req.language in ("hi", "es"):
        ans_t = translate_legal_text(answer_en, target_lang=req.language, source_lang="en", llm_client=llm_client)
        answer_localized = ans_t["translated_text"] or answer_en
        answer_translation_mode = ans_t["translation_mode"]

    returned_keys = [r["document_key"] for r in nlp_results] or [
        r["document_key"] for r in (llm_out or {}).get("precedents", [])
    ]
    session_store.append_turn(req.session_id, clean_msg, answer_localized, intent, req.intelligence_mode, returned_keys)

    return {
        "success": True,
        "session_id": req.session_id,
        "intent": intent,
        "intelligence_mode": req.intelligence_mode,
        "explanation_mode": req.explanation_mode,
        "original_query": clean_msg,
        "translated_query": query_en,
        "translation_used": t_info["translation_used"],
        "translation_mode": t_info["translation_mode"],
        "answer": answer_localized,
        "answer_en": answer_en,
        "answer_translation_mode": answer_translation_mode,
        "nlp_results": nlp_results,
        "llm_result": llm_out,
        "citations_info": citations_info,
        "comparison": comparison_info,
        "active_cases": sess["active_cases"],
        "disclaimer": LEGAL_DISCLAIMER,
        "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@router.post("/reset")
async def assistant_reset(req: AssistantResetRequest):
    session_store.reset(req.session_id)
    return {"success": True, "session_id": req.session_id, "reset": True}
