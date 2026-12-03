"""
app/routers/analysis.py - PDF Upload (PyMuPDF), Legal Document Analysis, Summarization & NLP Lab.
"""

import re
import time
from collections import Counter
from typing import Any, Dict, List, Optional

import numpy as np
import pymupdf
from fastapi import APIRouter, File, HTTPException, UploadFile, status
from pydantic import BaseModel, Field

from app.services import engine
from src.retrieval.bm25_retriever import legal_tokenize
from src.retrieval.multilingual import translate_legal_text
from src.retrieval.temporal_and_enrichment import (
    extract_legal_issues_from_text,
    extract_statutes_and_sections,
)

router = APIRouter(prefix="/api", tags=["Document Analysis & NLP Laboratory"])


class TextAnalysisRequest(BaseModel):
    text: str = Field(..., min_length=20, max_length=200000)
    document_id: str = Field("uploaded_case", max_length=100)
    summary_sentences: int = Field(5, ge=1, le=15)


class NLPLabRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=10000)
    include_embeddings: bool = Field(True)


def _extractive_legal_summary(
    text: str,
    rhetorical_paragraphs: List[Dict[str, Any]],
    max_sentences: int = 5,
) -> List[Dict[str, Any]]:
    """
    Deterministic extractive summarization prioritizing ISSUES, REASONING, DECISION, and FACTS
    paragraphs without any LLM.
    """
    role_priority = {
        "ISSUES": 1.4,
        "DECISION": 1.35,
        "REASONING": 1.25,
        "FACTS": 1.1,
        "ARGUMENTS": 0.95,
        "PROCEDURAL": 0.6,
    }
    scored_sents = []
    for p in rhetorical_paragraphs:
        role = p.get("predicted_role", "REASONING")
        w = role_priority.get(role, 1.0)
        p_txt = re.sub(r"\s+", " ", p.get("text", "")).strip()
        for s in re.split(r"(?<=[.!?])\s+", p_txt):
            if 40 <= len(s) <= 400:
                tokens = legal_tokenize(s)
                # Score by substantive length + statutory cue + rhetorical role weight
                sig_bonus = 1.2 if ("section" in tokens or "article" in tokens or "held" in tokens) else 1.0
                score = w * sig_bonus * min(1.5, len(tokens) / 20.0)
                scored_sents.append((score, role, p.get("page_number"), s))

    scored_sents.sort(key=lambda x: -x[0])
    seen = set()
    summary = []
    for score, role, page, s in scored_sents:
        if s in seen:
            continue
        seen.add(s)
        summary.append({
            "sentence": s,
            "rhetorical_role": role,
            "page_number": page,
            "salience_score": round(score, 4),
        })
        if len(summary) >= max_sentences:
            break
    return summary


def _extract_legal_relations(
    entities: List[Dict[str, Any]],
    statutes_info: Dict[str, set],
    citations: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Extract structured legal relations connecting parties/courts, statutes, sections, and cited cases.
    """
    relations = []
    persons = sorted({e.get("text", "") for e in entities if e.get("label") == "PERSON" and e.get("text")})[:6]
    courts = sorted({e.get("text", "") for e in entities if e.get("label") == "COURT" and e.get("text")})[:4]
    statutes = sorted(list(statutes_info.get("statutes", set())))[:6]
    sections = sorted(list(statutes_info.get("sections", set())))[:8]

    for court in courts:
        for stat in statutes[:3]:
            relations.append({"subject": court, "relation": "INTERPRETS_STATUTE", "object": stat})
    for stat in statutes[:3]:
        for sec in sections[:4]:
            relations.append({"subject": stat, "relation": "CONTAINS_PROVISION", "object": sec})
    for person in persons[:3]:
        for cit in citations[:3]:
            cit_txt = cit.get("raw_text") or cit.get("normalized_text") or cit.get("target_document_key") or ""
            if cit_txt:
                relations.append({"subject": person, "relation": "ASSOCIATED_WITH_PRECEDENT", "object": cit_txt})
    return relations[:20]


def _run_full_document_analysis(
    text: str,
    document_id: str,
    pages: Optional[List[Dict[str, Any]]] = None,
    summary_sentences: int = 5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    service = engine.intelligence_service
    pipeline = service.pipeline

    # Run LegalNER + Rhetorical Roles + Citation Extraction via LawLingoPipeline
    pipe_out = pipeline.analyze_text(text=text[:40000], document_id=document_id)
    cit_res = service.citation_module.extract_and_resolve_citations(text=text[:40000], source_document_key=document_id)

    entities = pipe_out.get("entities", [])
    paragraphs = pipe_out.get("paragraphs", [])

    # Attach approximate page references to paragraphs if PDF pages were supplied
    if pages:
        for p in paragraphs:
            snippet_head = (p.get("text") or "")[:50]
            matched_page = 1
            for pg in pages:
                if snippet_head and snippet_head in pg["text"]:
                    matched_page = pg["page_number"]
                    break
            p["page_number"] = matched_page

    statutes_info = extract_statutes_and_sections(text)
    issues = extract_legal_issues_from_text(text, max_issues=5)
    summary = _extractive_legal_summary(text, paragraphs, max_sentences=summary_sentences)
    resolved_cits = cit_res.get("resolved_citations", [])
    external_cits = cit_res.get("unresolved_external_citations", [])
    relations = _extract_legal_relations(entities, statutes_info, resolved_cits + external_cits)

    role_dist = Counter(p.get("predicted_role", "UNKNOWN") for p in paragraphs)
    ent_dist = Counter(e.get("label", "UNKNOWN") for e in entities)

    return {
        "success": True,
        "document_id": document_id,
        "total_characters": len(text),
        "total_words": len(text.split()),
        "total_pages": len(pages) if pages else None,
        "pages": pages,
        "legal_issues": issues,
        "statutes": sorted(list(statutes_info["statutes"])),
        "sections": sorted(list(statutes_info["sections"])),
        "extractive_summary": summary,
        "entities": entities[:150],
        "entity_distribution": dict(ent_dist),
        "rhetorical_paragraphs": paragraphs[:100],
        "rhetorical_distribution": dict(role_dist),
        "citations": {
            "total_citations": cit_res.get("total_case_citations", cit_res.get("total_citations_count", 0)),
            "resolved_intra_corpus": resolved_cits,
            "external_precedents": external_cits[:30],
        },
        "relations": relations,
        "analysis_latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


@router.post("/analyze/pdf")
async def analyze_uploaded_pdf(file: UploadFile = File(...), summary_sentences: int = 5):
    """
    Upload a legal judgment PDF, extract page-referenced text with PyMuPDF, and run
    full automatic legal intelligence analysis (NER, rhetorical roles, summary, citations, relations).
    """
    if not engine.initialized:
        raise HTTPException(status_code=503, detail="Engine initializing.")
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only .pdf files are supported.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded PDF is empty.")
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="PDF exceeds 25 MB limit.")

    try:
        doc = pymupdf.open(stream=raw_bytes, filetype="pdf")
        pages = []
        full_parts = []
        for idx, page in enumerate(doc, start=1):
            p_text = page.get_text("text").strip()
            pages.append({"page_number": idx, "char_count": len(p_text), "text": p_text})
            if p_text:
                full_parts.append(f"===== PAGE {idx} =====\n{p_text}")
        doc.close()
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to parse PDF with PyMuPDF: {str(e)}")

    full_text = "\n\n".join(full_parts).strip()
    if len(full_text) < 20:
        raise HTTPException(status_code=422, detail="PDF contains insufficient extractable text (may require OCR).")

    return _run_full_document_analysis(
        text=full_text,
        document_id=file.filename,
        pages=pages,
        summary_sentences=summary_sentences,
    )


@router.post("/analyze/text")
async def analyze_raw_text(req: TextAnalysisRequest):
    """Analyze pasted legal judgment text (NER, rhetorical roles, summary, citations, relations)."""
    if not engine.initialized:
        raise HTTPException(status_code=503, detail="Engine initializing.")
    return _run_full_document_analysis(
        text=req.text.strip(),
        document_id=req.document_id,
        pages=None,
        summary_sentences=req.summary_sentences,
    )


@router.post("/nlp/lab")
async def nlp_laboratory(req: NLPLabRequest):
    """
    Interactive NLP Laboratory exposing tokenization, lemmatization, POS tagging,
    sentence segmentation, LegalNER, Rhetorical Role prediction, and SBERT embedding inspection.
    """
    if not engine.initialized:
        raise HTTPException(status_code=503, detail="Engine initializing.")
    clean_text = req.text.strip()
    if not clean_text:
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    nlp = engine.get_spacy()
    doc = nlp(clean_text[:5000])

    tokens_info = [
        {
            "text": tok.text,
            "lemma": tok.lemma_,
            "pos": tok.pos_,
            "tag": tok.tag_,
            "dep": tok.dep_,
            "head": tok.head.text,
            "is_stop": tok.is_stop,
        }
        for tok in doc
        if not tok.is_space
    ]
    sentences = [s.text.strip() for s in doc.sents if s.text.strip()]
    legal_toks = legal_tokenize(clean_text)

    # Compute top BoW / TF-IDF term weights over the input text for visual inspection
    tok_counts = Counter(legal_toks)
    total_toks = max(1, len(legal_toks))
    bow_tfidf_preview = [
        {
            "term": term,
            "tf_count": count,
            "tf_norm": round(count / total_toks, 4),
        }
        for term, count in tok_counts.most_common(12)
    ]

    ner_res = engine.intelligence_service.pipeline.ner_service.extract_entities(clean_text[:2000])
    rr_res = engine.intelligence_service.pipeline.rhetorical_service.classify_paragraph(clean_text[:2000])

    embedding_info = None
    if req.include_embeddings and engine.explainer and engine.explainer.retriever:
        vec = engine.explainer.retriever.semantic.model.encode([clean_text[:1000]], normalize_embeddings=True)[0]
        embedding_info = {
            "model": "sentence-transformers/all-MiniLM-L6-v2",
            "dimension": int(vec.shape[0]),
            "l2_norm": round(float(np.linalg.norm(vec)), 6),
            "preview_first_16": [round(float(x), 5) for x in vec[:16]],
        }

    return {
        "success": True,
        "text_length": len(clean_text),
        "sentences": sentences,
        "legal_tokens": legal_toks,
        "bow_tfidf_preview": bow_tfidf_preview,
        "spacy_tokens": tokens_info,
        "ner": ner_res,
        "rhetorical_role": rr_res,
        "embedding": embedding_info,
    }


class TranslateRequest(BaseModel):
    text: str = Field(..., min_length=2, max_length=10000)
    target_lang: str = Field("hi", pattern="^(en|hi|es)$")
    source_lang: Optional[str] = Field("en", pattern="^(en|hi|es)$")


@router.post("/translate")
async def translate_text_endpoint(req: TranslateRequest):
    """
    Translate legal queries or extractive summaries between English, Hindi, and Spanish.
    Preserves original citations and statutory references verbatim and discloses translation mode.
    """
    llm_client = getattr(engine.llm_pipeline, "client", None) if engine.llm_pipeline else None
    result = translate_legal_text(
        req.text,
        target_lang=req.target_lang,
        source_lang=req.source_lang,
        llm_client=llm_client,
    )
    return {"success": True, **result}
