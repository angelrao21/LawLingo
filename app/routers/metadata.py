"""
app/routers/metadata.py - Model Metadata, Training Curves, Benchmarks, Dataset Stats,
Case Explorer, and Citation Network APIs.
"""

import json
import os
from typing import Any, Dict, Optional

import pandas as pd
from fastapi import APIRouter, HTTPException, Query

from app.routers.analysis import _run_full_document_analysis
from app.services import engine

router = APIRouter(prefix="/api", tags=["Models, Benchmarks, Datasets & Citation Graph"])


def _load_json_safe(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@router.get("/models/metadata")
async def get_models_metadata():
    """
    Expose genuine training histories, hyperparameters, checkpoints, and honest architecture metadata.
    """
    cached = engine.cache.get("meta:models")
    if cached is not None:
        return cached

    ner_eval = _load_json_safe("data/reports/model_evaluation/legal_ner_evaluation.json")
    rr_eval = _load_json_safe("data/reports/model_evaluation/rhetorical_evaluation.json")
    classical = _load_json_safe("data/reports/model_evaluation/classical_baselines_metrics.json")
    reranker = _load_json_safe("data/reports/model_evaluation/reranker_training_summary.json")
    ner_meta = _load_json_safe("models/legal_ner_inlegalbert/best_tuned_checkpoint/model_metadata.json")
    rr_meta = _load_json_safe("models/rhetorical_roles_inlegalbert/best_tuned_checkpoint/model_metadata.json")
    phase10_models = _load_json_safe("data/reports/model_evaluation/phase10_model_improvements.json")

    payload = {
        "success": True,
        "models": {
            "legal_ner": {"metadata": ner_meta, "evaluation": ner_eval},
            "rhetorical_roles": {"metadata": rr_meta, "evaluation": rr_eval},
            "classical_baselines": classical,
            "precedent_reranker": reranker,
            "phase10_improvements": phase10_models,
        },
    }
    engine.cache.set("meta:models", payload)
    return payload


@router.get("/benchmarks")
async def get_benchmarks():
    """
    Expose genuine Phase 3 (7 NLP methods + ablations), Phase 4 (NLP vs. live Gemini),
    and Phase 7 (validation tuning, mode-separated LLM breakdown, error analysis) results.
    """
    cached = engine.cache.get("meta:benchmarks")
    if cached is not None:
        return cached

    phase3 = _load_json_safe("data/reports/retrieval_evaluation/phase3_nlp_benchmark.json")
    phase4 = _load_json_safe("data/reports/retrieval_evaluation/phase4_nlp_vs_llm_comparison.json")
    phase7 = _load_json_safe("data/reports/retrieval_evaluation/phase7_research_validation.json")
    phase10 = _load_json_safe("data/reports/retrieval_evaluation/phase10_retrieval_validation.json")
    payload = {
        "success": True,
        "phase3_nlp_benchmark": phase3,
        "phase4_nlp_vs_llm": phase4,
        "phase7_research_validation": phase7,
        "phase10_research_validation": phase10,
    }
    engine.cache.set("meta:benchmarks", payload)
    return payload


@router.get("/datasets/stats")
async def get_dataset_stats():
    """
    Expose verified LegalEval training dataset statistics and Supreme Court corpus statistics.
    """
    cached = engine.cache.get("meta:datasets_stats")
    if cached is not None:
        return cached

    manifest = _load_json_safe("data/training/verified/dataset_manifest.json")
    df = engine.get_source_lookup()
    year_counts = {str(k): int(v) for k, v in df["judgment_year"].value_counts().sort_index().items()}
    payload = {
        "success": True,
        "corpus": {
            "jurisdiction": "Supreme Court of India",
            "total_judgments": int(len(df)),
            "total_chunks": 70711,
            "years_covered": year_counts,
            "judgments_by_year": year_counts,
        },
        "verified_training_datasets": manifest,
    }
    engine.cache.set("meta:datasets_stats", payload)
    return payload


@router.get("/cases")
async def list_cases(
    search: Optional[str] = Query(None, max_length=200),
    year: Optional[int] = Query(None, ge=1950, le=2030),
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
):
    """
    Browse and filter the 2,488-judgment Supreme Court corpus.
    """
    df = engine.get_source_lookup()
    filtered = df
    if year is not None:
        filtered = filtered[filtered["judgment_year"] == year]
    if search and search.strip():
        q = search.strip().lower()
        mask = (
            filtered["case_name"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["document_key"].fillna("").str.lower().str.contains(q, regex=False)
            | filtered["citation"].fillna("").str.lower().str.contains(q, regex=False)
        )
        filtered = filtered[mask]

    total = int(len(filtered))
    page_df = filtered.iloc[offset: offset + limit]
    items = []
    for _, row in page_df.iterrows():
        items.append({
            "document_key": str(row["document_key"]),
            "case_name": row.get("case_name") or str(row["document_key"]),
            "citation": row.get("citation") or "",
            "judgment_year": int(row["judgment_year"]) if pd.notna(row.get("judgment_year")) else None,
            "decision_date": row.get("decision_date") or "",
            "judge": row.get("judge") or "",
            "disposal_nature": row.get("disposal_nature") or "",
        })
    return {"total": total, "limit": limit, "offset": offset, "cases": items}


@router.get("/citations/network")
async def get_citation_network(
    case_id: Optional[str] = Query(None, description="Optional document_key to center the citation graph on"),
    limit: int = Query(25, ge=5, le=100),
):
    """
    Return interactive citation network nodes and directed edges for a specific case or sample corpus cases.
    """
    if not engine.initialized or engine.intelligence_service is None:
        raise HTTPException(status_code=503, detail="Engine initializing.")

    service = engine.intelligence_service
    nodes_map: Dict[str, Dict[str, Any]] = {}
    edges = []

    if case_id and case_id.strip():
        target_keys = [case_id.strip()]
    else:
        df = engine.get_source_lookup()
        target_keys = [str(k) for k in df["document_key"].head(min(8, limit)).tolist()]

    for dk in target_keys:
        text = service.load_judgment_text(dk)
        if not text:
            continue
        nodes_map[dk] = {"id": dk, "label": dk, "type": "SOURCE_CASE"}
        cit_res = service.citation_module.extract_and_resolve_citations(text=text[:30000], source_document_key=dk)
        for edge in cit_res.get("directed_edges", [])[:limit]:
            tgt = edge.get("target_document_key") or edge.get("target")
            if tgt:
                if tgt not in nodes_map:
                    nodes_map[tgt] = {"id": tgt, "label": tgt, "type": "CITED_CASE"}
                edges.append({
                    "source": dk,
                    "target": tgt,
                    "citation_text": edge.get("raw_text") or edge.get("citation") or tgt,
                })

    if case_id and not nodes_map:
        raise HTTPException(status_code=404, detail=f"Case '{case_id}' not found.")

    return {
        "success": True,
        "center_case": case_id,
        "node_count": len(nodes_map),
        "edge_count": len(edges),
        "nodes": list(nodes_map.values()),
        "edges": edges,
    }


@router.post("/demo/analyze-sample/{doc_key}")
async def analyze_sample_judgment_pdf(doc_key: str):
    """
    Demo workflow: runs live PyMuPDF extraction + full legal analysis on an authentic
    Supreme Court judgment PDF stored on disk.
    """
    import pymupdf

    clean_key = doc_key.strip()
    year = clean_key.split("_")[0] if "_" in clean_key else "2023"
    pdf_path = os.path.join("data/raw/judgments", year, f"{clean_key}.pdf")
    if not os.path.exists(pdf_path):
        raise HTTPException(status_code=404, detail=f"Sample PDF not found for '{clean_key}'.")

    doc = pymupdf.open(pdf_path)
    pages = []
    full_parts = []
    for idx, page in enumerate(doc, start=1):
        p_text = page.get_text("text").strip()
        pages.append({"page_number": idx, "char_count": len(p_text), "text": p_text})
        if p_text:
            full_parts.append(f"===== PAGE {idx} =====\n{p_text}")
    doc.close()

    full_text = "\n\n".join(full_parts).strip()
    return _run_full_document_analysis(
        text=full_text,
        document_id=f"{clean_key}.pdf",
        pages=pages,
        summary_sentences=5,
    )
