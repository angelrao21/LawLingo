"""
LawLingo Integrated Legal Intelligence Pipeline.

Unifies:
1. Fine-tuned LegalNER token classification (PERSON, ORGANIZATION, LOCATION, COURT, DATE, etc.)
2. Fine-tuned Rhetorical Role sequence classification (FACTS, ISSUES, ARGUMENTS, EVIDENCE, REASONING, DECISION, PROCEDURAL)
3. Deterministic Legal Citation Extraction & Normalization (Neutral, SCR, SCC, AIR, Statutes, Sections)
4. Lexical (BM25), Dense (Semantic), and Hybrid (RRF) Retrieval

Features:
- Exact character offset tracking (local paragraph and global document offsets)
- Confidence scores for all neural predictions and role probability distributions
- Complete source metadata and provenance preservation
- Error handling, malformed input guards, and structured logging
- Seamless on-the-fly enrichment of retrieved search candidates
"""

import os
import re
import time
import logging
from typing import List, Dict, Any, Optional, Union, Tuple

from src.pipeline.ner_inference import LegalNERInferenceService
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.citation.extractor import LegalCitationExtractor
from src.citation.models import ExtractedCitation

logger = logging.getLogger("LawLingo.Pipeline")


def split_judgment_into_paragraphs(text: str) -> List[Dict[str, Any]]:
    """
    Splits legal judgment text into paragraphs while preserving exact
    global character offsets [char_start, char_end].
    """
    if not text:
        return []

    paragraphs = []
    # Match non-empty text blocks separated by double-newlines or trailing whitespace/EOF
    pattern = re.compile(r"(\S(?:.*?\S)?)(?:\n\s*\n|\s*\Z)", re.DOTALL)

    for idx, match in enumerate(pattern.finditer(text)):
        para_text = match.group(1).strip()
        if para_text:
            # Find exact character offsets of trimmed text in original string
            start_char = match.start(1)
            end_char = start_char + len(para_text)
            paragraphs.append({
                "paragraph_index": idx,
                "text": para_text,
                "char_start": start_char,
                "char_end": end_char,
            })

    if not paragraphs and text.strip():
        # Fallback if no double-newlines
        paragraphs.append({
            "paragraph_index": 0,
            "text": text.strip(),
            "char_start": 0,
            "char_end": len(text.strip()),
        })

    return paragraphs


_DEFAULT_NER_PATH = (
    "models/legal_ner_minilm/best_tuned_checkpoint"
    if os.path.exists("models/legal_ner_minilm/best_tuned_checkpoint")
    else "models/legal_ner_inlegalbert/best_tuned_checkpoint"
)
_DEFAULT_RR_PATH = (
    "models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint"
    if os.path.exists("models/rhetorical_roles_minilm/phase10_checkpoint/best_checkpoint")
    else "models/rhetorical_roles_inlegalbert/best_tuned_checkpoint"
)


class LawLingoPipeline:
    """
    Integrated LawLingo End-to-End Pipeline.
    """

    def __init__(
        self,
        ner_service: Optional[LegalNERInferenceService] = None,
        rhetorical_service: Optional[RhetoricalRoleInferenceService] = None,
        citation_extractor: Optional[LegalCitationExtractor] = None,
        ner_model_path: str = _DEFAULT_NER_PATH,
        rhetorical_model_path: str = _DEFAULT_RR_PATH,
        retriever: Optional[Any] = None,
        auto_load_models: bool = True,
    ):
        start_time = time.time()
        logger.info("Initializing LawLingo Integrated Pipeline...")

        # 1. LegalNER Service
        if ner_service is not None:
            self.ner_service = ner_service
        elif auto_load_models:
            self.ner_service = LegalNERInferenceService(model_name_or_path=ner_model_path)
        else:
            self.ner_service = None

        # 2. Rhetorical Role Service
        if rhetorical_service is not None:
            self.rhetorical_service = rhetorical_service
        elif auto_load_models:
            self.rhetorical_service = RhetoricalRoleInferenceService(model_name_or_path=rhetorical_model_path)
        else:
            self.rhetorical_service = None

        # 3. Legal Citation Extractor & Normalizer
        if citation_extractor is not None:
            self.citation_extractor = citation_extractor
        else:
            self.citation_extractor = LegalCitationExtractor(auto_load_matcher=True)

        # 4. Optional Connected Retriever (BM25, Semantic, or Hybrid)
        self.retriever = retriever

        elapsed = time.time() - start_time
        logger.info(f"LawLingo Integrated Pipeline initialized successfully in {elapsed:.2f}s.")

    def analyze_text(
        self,
        text: str,
        document_id: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Executes complete, end-to-end legal intelligence analysis on input judgment text:
        1. Paragraph segmentation with character offset traceability.
        2. Rhetorical role classification per paragraph (with confidence scores & distributions).
        3. LegalNER entity extraction with exact character offsets & confidence scores.
        4. Citation extraction and normalization (neutral citations, SCR, SCC, AIR, statutes, sections).
        5. Synthesis of structured document-level summary.
        """
        t0 = time.time()
        doc_id = document_id or "unassigned_doc"
        doc_meta = metadata.copy() if metadata else {}

        if not text or not isinstance(text, str) or not text.strip():
            logger.warning(f"Empty text provided for document_id={doc_id}.")
            return {
                "document_id": doc_id,
                "metadata": doc_meta,
                "total_paragraphs": 0,
                "paragraphs": [],
                "entities": [],
                "citations": [],
                "processing_time_ms": 0.0,
            }

        logger.info(f"Analyzing document '{doc_id}' ({len(text)} chars)...")

        # 1. Paragraph Segmentation
        paragraphs = split_judgment_into_paragraphs(text)
        logger.debug(f"Segmented '{doc_id}' into {len(paragraphs)} paragraphs.")

        # 2. Rhetorical Role Classification per paragraph
        analyzed_paragraphs = []
        role_counts = {}

        for p in paragraphs:
            p_text = p["text"]
            p_idx = p["paragraph_index"]

            if self.rhetorical_service is not None:
                rr_res = self.rhetorical_service.classify_paragraph(
                    paragraph_text=p_text,
                    paragraph_index=p_idx,
                    source_reference=f"{doc_id}_p{p_idx}",
                )
            else:
                rr_res = {
                    "primary_role": "PROCEDURAL",
                    "confidence": 0.0,
                    "role_distribution": {},
                    "paragraph_index": p_idx,
                    "source": "unloaded",
                }

            role_label = rr_res["primary_role"]
            role_counts[role_label] = role_counts.get(role_label, 0) + 1

            analyzed_paragraphs.append({
                "paragraph_index": p_idx,
                "char_start": p["char_start"],
                "char_end": p["char_end"],
                "text": p_text,
                "rhetorical_role": {
                    "primary_role": role_label,
                    "confidence": rr_res["confidence"],
                    "distribution": rr_res["role_distribution"],
                },
                "entities": [],
                "citations": [],
            })

        # 3. LegalNER Inference
        all_ner_entities = []
        if self.ner_service is not None:
            # Run on full text or per paragraph
            for ap in analyzed_paragraphs:
                p_text = ap["text"]
                p_offset = ap["char_start"]
                p_entities = self.ner_service.extract_entities(
                    text=p_text,
                    confidence_threshold=0.20,
                    source_reference=f"{doc_id}_p{ap['paragraph_index']}",
                )
                # Adjust offsets to document-global coordinates
                for ent in p_entities:
                    global_ent = {
                        "label": ent["label"],
                        "text": ent["text"],
                        "start_char": p_offset + ent["start_char"],
                        "end_char": p_offset + ent["end_char"],
                        "confidence": ent["confidence"],
                        "paragraph_index": ap["paragraph_index"],
                        "source": "neural_ner",
                    }
                    ap["entities"].append(global_ent)
                    all_ner_entities.append(global_ent)

        # 4. Citation Extraction & Normalization
        all_citations = []
        if self.citation_extractor is not None:
            extracted_cits = self.citation_extractor.extract(text)
            for cit in extracted_cits:
                c_dict = cit.to_dict() if hasattr(cit, "to_dict") else {
                    "citation_type": getattr(cit, "citation_type", "citation"),
                    "subtype": getattr(cit, "subtype", None),
                    "raw_text": getattr(cit, "raw_text", getattr(cit, "matched_text", "")),
                    "start": getattr(cit, "start", getattr(cit, "start_char", 0)),
                    "end": getattr(cit, "end", getattr(cit, "end_char", 0)),
                    "normalized": getattr(cit, "normalized", getattr(cit, "normalized_text", "")),
                    "match_status": getattr(cit, "match_status", "UNMATCHED"),
                    "metadata": getattr(cit, "metadata", {}),
                }

                cit_dict = {
                    "citation_type": c_dict.get("citation_type"),
                    "subtype": c_dict.get("subtype"),
                    "matched_text": c_dict.get("raw_text"),
                    "normalized_text": c_dict.get("normalized"),
                    "start_char": c_dict.get("start"),
                    "end_char": c_dict.get("end"),
                    "match_status": c_dict.get("match_status"),
                    "metadata": c_dict.get("metadata", {}),
                    "source": "citation_extractor",
                    "confidence": 1.0,
                }
                all_citations.append(cit_dict)

                # Associate with corresponding paragraph
                c_start = cit_dict["start_char"]
                for ap in analyzed_paragraphs:
                    if ap["char_start"] <= c_start < ap["char_end"]:
                        ap["citations"].append(cit_dict)
                        break

        # 5. Entity & Citation Synthesis (Hybrid Entity Catalog)
        unified_entities = self._synthesize_hybrid_entities(all_ner_entities, all_citations)

        elapsed_ms = round((time.time() - t0) * 1000, 2)
        logger.info(f"Analysis completed for '{doc_id}' in {elapsed_ms}ms ({len(unified_entities)} entities, {len(all_citations)} citations).")

        return {
            "document_id": doc_id,
            "metadata": doc_meta,
            "total_paragraphs": len(analyzed_paragraphs),
            "role_distribution_summary": role_counts,
            "paragraphs": analyzed_paragraphs,
            "entities": unified_entities,
            "citations": all_citations,
            "procedural_paragraphs": [p for p in analyzed_paragraphs if p["rhetorical_role"]["primary_role"] == "PROCEDURAL"],
            "decision_paragraphs": [p for p in analyzed_paragraphs if p["rhetorical_role"]["primary_role"] == "DECISION"],
            "statutory_provisions": list({c["normalized_text"] for c in all_citations if c["citation_type"] in ("statute", "section")}),
            "cases_cited": list({c["normalized_text"] for c in all_citations if c["citation_type"] == "case_citation"}),
            "processing_time_ms": elapsed_ms,
        }

    def _synthesize_hybrid_entities(
        self,
        ner_entities: List[Dict[str, Any]],
        citations: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """
        Synthesizes neural NER entities and deterministic citations into a unified,
        non-overlapping legal entity catalog with provenance.
        """
        synthesized = []

        # Add all citation-derived entities first (highest deterministic precision)
        citation_spans = set()
        for c in citations:
            c_type = str(c.get("citation_type", "")).lower()
            if "case" in c_type or "precedent" in c_type:
                lbl = "CASE_CITATION"
            elif "statute" in c_type:
                lbl = "STATUTE"
            elif "section" in c_type:
                lbl = "SECTION"
            else:
                lbl = "LEGAL_REFERENCE"

            synthesized.append({
                "label": lbl,
                "text": c["matched_text"],
                "normalized_text": c["normalized_text"],
                "start_char": c["start_char"],
                "end_char": c["end_char"],
                "confidence": 1.0,
                "source": "citation_extractor",
                "match_status": c["match_status"],
            })
            citation_spans.add((c["start_char"], c["end_char"]))

        # Add neural entities that do not conflict with exact citation spans
        for ne in ner_entities:
            s, e = ne["start_char"], ne["end_char"]
            # Check overlap with citation spans
            overlap = any(not (e <= cs or s >= ce) for cs, ce in citation_spans)
            if not overlap:
                synthesized.append({
                    "label": ne["label"],
                    "text": ne["text"],
                    "normalized_text": ne["text"],
                    "start_char": s,
                    "end_char": e,
                    "confidence": ne["confidence"],
                    "source": "neural_ner",
                    "match_status": "UNVERIFIED_MODEL_PREDICTION",
                })

        synthesized.sort(key=lambda x: x["start_char"])
        return synthesized

    def search_and_enrich(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "chunk",
    ) -> Dict[str, Any]:
        """
        Executes retrieval (BM25, Semantic, or Hybrid) and enriches every retrieved candidate
        with on-the-fly LegalNER entity recognition and Rhetorical Role discourse classification.

        Preserves all original retrieval rankings, scores, document IDs, chunk IDs, and metadata.
        """
        if self.retriever is None:
            raise RuntimeError("No retriever connected to LawLingoPipeline. Pass a retriever to __init__.")

        t0 = time.time()
        logger.info(f"Executing hybrid search for query: '{query}' (top_k={top_k}, mode={mode})...")

        # Call existing retriever (preserves all retrieval logic untouched)
        if mode == "document" and hasattr(self.retriever, "retrieve_documents"):
            retrieval_results = self.retriever.retrieve_documents(query, top_k=top_k)
        elif hasattr(self.retriever, "retrieve_chunks"):
            retrieval_results = self.retriever.retrieve_chunks(query, top_k=top_k)
        elif hasattr(self.retriever, "retrieve"):
            retrieval_results = self.retriever.retrieve(query, top_k=top_k)
        else:
            raise AttributeError("Connected retriever does not implement retrieve_chunks or retrieve.")

        enriched_candidates = []
        for cand in retrieval_results:
            c_text = cand.get("chunk_text") or cand.get("text") or cand.get("snippet", "")
            c_id = cand.get("chunk_id") or cand.get("document_key") or "cand"

            # Enrich candidate with model predictions
            analysis = self.analyze_text(
                text=c_text,
                document_id=c_id,
                metadata=cand.get("metadata", {}),
            )

            # Determine dominant rhetorical role of the chunk
            dominant_role = "UNKNOWN"
            dominant_conf = 0.0
            if analysis["paragraphs"]:
                p0_role = analysis["paragraphs"][0]["rhetorical_role"]
                dominant_role = p0_role["primary_role"]
                dominant_conf = p0_role["confidence"]

            enriched_cand = cand.copy()
            enriched_cand["enrichment"] = {
                "dominant_rhetorical_role": dominant_role,
                "role_confidence": dominant_conf,
                "entities_found": [
                    {"label": e["label"], "text": e["text"], "confidence": e["confidence"]}
                    for e in analysis["entities"]
                ],
                "citations_found": [
                    {"type": c["citation_type"], "text": c["normalized_text"]}
                    for c in analysis["citations"]
                ],
            }
            enriched_candidates.append(enriched_cand)

        elapsed_ms = round((time.time() - t0) * 1000, 2)
        return {
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "retrieval_time_ms": elapsed_ms,
            "candidates": enriched_candidates,
        }
