"""
src/intelligence/legal_intelligence_service.py - Unified Legal Intelligence Service for LawLingo.

Connects:
- Hybrid Retrieval (RRF k=60)
- LegalNER Entity Intelligence
- Citation Resolution & Precedent Network
- Rhetorical Discourse Intelligence
- Relational Case Knowledge Graph

Preserves all retrieval rankings, scores, and document IDs.
Provides high-level APIs for judgment intelligence extraction and end-to-end legal search enrichment.
"""

import os
import re
import sys
import time
import logging
from typing import List, Dict, Any, Optional

from src.retrieval.hybrid_retriever import HybridRetriever
from src.intelligence.entity_intelligence import EntityIntelligenceModule
from src.intelligence.citation_intelligence import CitationIntelligenceModule
from src.intelligence.rhetorical_intelligence import RhetoricalIntelligenceModule
from src.intelligence.case_graph import LegalCaseGraph
from src.pipeline.integrated_pipeline import LawLingoPipeline

logger = logging.getLogger("LawLingo.Intelligence.Service")


def get_best_discourse_excerpt(paragraphs: List[Dict[str, Any]], max_chars: int = 300) -> str:
    """Finds the first substantive paragraph exceeding 40 characters and strips page banners."""
    if not paragraphs:
        return ""
    for p in paragraphs:
        txt = p.get("text", "")
        cleaned = re.sub(r"===== PAGE \d+ =====\s*", "", txt).strip()
        if len(cleaned) > 40:
            return cleaned[:max_chars]
    return ""


class LegalIntelligenceService:
    """
    Unified Legal Intelligence Service integrating retrieval, neural models,
    deterministic citations, and relational graph representations.
    """

    def __init__(
        self,
        retriever: Optional[HybridRetriever] = None,
        entity_module: Optional[EntityIntelligenceModule] = None,
        citation_module: Optional[CitationIntelligenceModule] = None,
        rhetorical_module: Optional[RhetoricalIntelligenceModule] = None,
        source_lookup_path: str = "data/processed/source_lookup.parquet",
        preprocessed_dir: str = "data/processed/preprocessed",
        auto_load: bool = True,
    ):
        self.source_lookup_path = source_lookup_path
        self.preprocessed_dir = preprocessed_dir

        logger.info("Initializing LawLingo Legal Intelligence Service...")

        # 1. Retriever
        if retriever is not None:
            self.retriever = retriever
        elif auto_load and os.path.exists("data/indexes/bm25") and os.path.exists("data/indexes/semantic"):
            try:
                self.retriever = HybridRetriever.load(
                    bm25_dir="data/indexes/bm25",
                    semantic_dir="data/indexes/semantic",
                    source_lookup_path=source_lookup_path,
                    device="cpu",
                )
            except Exception as e:
                logger.warning(f"Could not auto-load HybridRetriever: {e}")
                self.retriever = None
        else:
            self.retriever = None

        # 2. Base Pipeline for Neural Models & Citations
        self.pipeline = LawLingoPipeline(auto_load_models=auto_load)

        # 3. Intelligence Modules
        self.entity_module = entity_module or EntityIntelligenceModule(
            ner_service=self.pipeline.ner_service,
            citation_extractor=self.pipeline.citation_extractor,
        )
        self.citation_module = citation_module or CitationIntelligenceModule(
            extractor=self.pipeline.citation_extractor,
            source_lookup_path=source_lookup_path,
        )
        self.rhetorical_module = rhetorical_module or RhetoricalIntelligenceModule(
            rhetorical_service=self.pipeline.rhetorical_service,
            auto_load=auto_load,
        )

        logger.info("LawLingo Legal Intelligence Service initialized successfully.")

    def load_judgment_text(self, document_key: str) -> Optional[str]:
        """Loads canonical preprocessed judgment text from disk given document_key."""
        parts = document_key.split("_")
        if len(parts) >= 1 and parts[0].isdigit():
            year = parts[0]
            candidate_path = os.path.join(self.preprocessed_dir, year, f"{document_key}_FINAL_PREPROCESSED.txt")
            if os.path.exists(candidate_path):
                with open(candidate_path, "r", encoding="utf-8") as f:
                    return f.read()

        # Fallback search across years
        for yr in ["2023", "2024", "2025"]:
            cand = os.path.join(self.preprocessed_dir, yr, f"{document_key}_FINAL_PREPROCESSED.txt")
            if os.path.exists(cand):
                with open(cand, "r", encoding="utf-8") as f:
                    return f.read()

        logger.warning(f"Judgment text file not found for document_key: '{document_key}'.")
        return None

    def analyze_judgment(
        self,
        document_key: str,
        text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        graph: Optional[LegalCaseGraph] = None,
    ) -> Dict[str, Any]:
        """
        Executes deep legal intelligence analysis for a single Supreme Court judgment:
        - Discourse paragraph organization
        - Entity extraction & normalization
        - Precedent citation resolution
        - Relational graph population
        """
        t0 = time.time()
        doc_text = text or self.load_judgment_text(document_key)
        if not doc_text:
            raise ValueError(f"No text available for judgment '{document_key}'.")

        meta = metadata or {}
        case_title = meta.get("case_name") or meta.get("case_title") or document_key

        # 1. Base pipeline extraction
        base_analysis = self.pipeline.analyze_text(
            text=doc_text,
            document_id=document_key,
            metadata=meta,
        )

        # 2. Rhetorical Intelligence Organization
        rhetorical_res = self.rhetorical_module.organize_judgment_discourse(
            text=doc_text,
            document_key=document_key,
            paragraphs=base_analysis["paragraphs"],
        )

        # 3. Entity Intelligence Processing
        entity_res = self.entity_module.process_entities(
            raw_entities=base_analysis["entities"],
            document_key=document_key,
            document_text=doc_text,
        )

        # Link sections to statutes
        sections = entity_res["entities_by_category"].get("SECTION", [])
        statutes = entity_res["entities_by_category"].get("STATUTE", [])
        linked_sections = self.entity_module.link_sections_to_statutes(sections, statutes, doc_text)
        entity_res["entities_by_category"]["SECTION"] = linked_sections

        # 4. Citation Intelligence Resolution
        citation_res = self.citation_module.extract_and_resolve_citations(
            text=doc_text,
            source_document_key=document_key,
            paragraphs=base_analysis["paragraphs"],
        )

        # 5. Populate Legal Knowledge Graph
        active_graph = graph if graph is not None else LegalCaseGraph()
        active_graph.add_case(document_key, case_title, metadata=meta)

        # Add parties & organizations
        for p in entity_res["entities_by_category"].get("PERSON", []):
            active_graph.add_party_or_organization(
                p["normalized_text"], "PERSON", document_key, confidence=p["confidence"]
            )
        for org in entity_res["entities_by_category"].get("ORGANIZATION", []):
            active_graph.add_party_or_organization(
                org["normalized_text"], "ORGANIZATION", document_key, confidence=org["confidence"]
            )

        # Add statutes & sections
        for stat in statutes:
            active_graph.add_statute_and_section(
                statute_name=stat["normalized_text"],
                section_reference=None,
                document_key=document_key,
                paragraph_index=stat.get("paragraph_index"),
            )

        for sec in linked_sections:
            stat_name = sec.get("parent_statute") or "Unspecified Act"
            active_graph.add_statute_and_section(
                statute_name=stat_name,
                section_reference=sec["normalized_text"],
                document_key=document_key,
                paragraph_index=sec.get("paragraph_index"),
            )

        # Add directed citation relationships
        for edge in citation_res["directed_edges"]:
            active_graph.add_citation_relationship(
                source_document_key=document_key,
                target_document_key=edge["target"],
                citation_details=edge,
            )

        # Add key rhetorical paragraphs
        for p in rhetorical_res["key_reasoning_paragraphs"] + rhetorical_res["key_decision_paragraphs"]:
            active_graph.add_paragraph(
                document_key=document_key,
                paragraph_index=p["paragraph_index"],
                primary_role=p["primary_role"],
                confidence=p["confidence"],
                text_snippet=p["text"],
                char_start=p["char_start"],
                char_end=p["char_end"],
            )

        elapsed_ms = round((time.time() - t0) * 1000, 2)
        return {
            "document_key": document_key,
            "case_title": case_title,
            "metadata": meta,
            "analysis_time_ms": elapsed_ms,
            "rhetorical_intelligence": rhetorical_res,
            "entity_intelligence": entity_res,
            "citation_intelligence": citation_res,
            "graph": active_graph,
        }

    def search_and_build_intelligence(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "document",
    ) -> Dict[str, Any]:
        """
        Unified end-to-end search and legal intelligence workflow:
        1. Runs Hybrid RRF retrieval across 70,711 chunks / 2,488 cases.
        2. Preserves exact ranking scores and metadata.
        3. Enriches top-ranked cases with deep entity, citation, and rhetorical intelligence.
        4. Constructs unified inter-case relationship graph connecting retrieved authorities.
        """
        if self.retriever is None:
            raise RuntimeError("HybridRetriever is not loaded. Cannot execute search.")

        t0 = time.time()
        logger.info(f"Executing search & intelligence construction for query: '{query}' (top_k={top_k})...")

        # 1. Execute retrieval
        raw_results = self.retriever.retrieve(query, top_k=top_k, mode=mode, diversify=True)

        # 2. Global query knowledge graph
        query_graph = LegalCaseGraph()
        enriched_cases = []

        for rank, cand in enumerate(raw_results, start=1):
            dkey = cand.get("document_key")
            case_title = cand.get("case_name") or cand.get("case_title") or dkey
            score = cand.get("score") or cand.get("rrf_score", 0.0)

            # Analyze judgment intelligence
            judgment_intel = self.analyze_judgment(
                document_key=dkey,
                metadata=cand,
                graph=query_graph,
            )

            enriched_cases.append({
                "rank": rank,
                "document_key": dkey,
                "case_title": case_title,
                "retrieval_score": round(float(score), 6),
                "bm25_rank": cand.get("bm25_rank"),
                "semantic_rank": cand.get("semantic_rank"),
                "summary": {
                    "total_paragraphs": judgment_intel["rhetorical_intelligence"]["total_paragraphs"],
                    "role_distribution": judgment_intel["rhetorical_intelligence"]["role_counts"],
                    "statutes_referenced": judgment_intel["entity_intelligence"]["unique_entities_summary"].get("STATUTE", []),
                    "sections_invoked": judgment_intel["entity_intelligence"]["unique_entities_summary"].get("SECTION", []),
                    "resolved_precedent_citations": [
                        {"target": c["target_document_key"], "title": c["target_case_name"], "citation": c["normalized_text"]}
                        for c in judgment_intel["citation_intelligence"]["resolved_citations"]
                    ],
                    "external_precedents_count": judgment_intel["citation_intelligence"]["unresolved_external_count"],
                    "key_ratio_excerpt": (
                        get_best_discourse_excerpt(judgment_intel["rhetorical_intelligence"]["key_reasoning_paragraphs"])
                        or get_best_discourse_excerpt(judgment_intel["rhetorical_intelligence"]["discourse_sections"].get("ARGUMENTS", []))
                        or get_best_discourse_excerpt(judgment_intel["rhetorical_intelligence"]["paragraphs"])
                    ),
                    "operative_decision_excerpt": (
                        get_best_discourse_excerpt(judgment_intel["rhetorical_intelligence"]["key_decision_paragraphs"])
                        or get_best_discourse_excerpt(judgment_intel["rhetorical_intelligence"]["discourse_sections"].get("DECISION", []))
                        or get_best_discourse_excerpt(judgment_intel["rhetorical_intelligence"]["paragraphs"][-5:])
                    ),
                },
                "intelligence_details": judgment_intel,
            })

        total_elapsed_ms = round((time.time() - t0) * 1000, 2)
        return {
            "query": query,
            "mode": mode,
            "top_k": top_k,
            "total_processing_time_ms": total_elapsed_ms,
            "retrieved_cases": enriched_cases,
            "knowledge_graph": query_graph.to_dict(),
            "d3_network": query_graph.to_d3_network(),
        }
