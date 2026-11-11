"""
src/intelligence/citation_intelligence.py - Citation Intelligence Module for LawLingo.

Builds directed case-to-case citation networks, resolves citations against the 2023-2025
Supreme Court of India corpus, and categorizes citation resolution into:
- RESOLVED: Exact match to corpus document_key
- UNRESOLVED_EXTERNAL_PRECEDENT: Legitimate external citation outside corpus window
- AMBIGUOUS: Incomplete or ambiguous citation reference

Preserves full citation provenance, textual context, and character offsets.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
import pyarrow.parquet as pq

from src.citation.extractor import LegalCitationExtractor
from src.citation.matcher import CitationMatcher, simplify_key
from src.citation.models import ExtractedCitation, MatchStatus, CaseCitationSubtype

logger = logging.getLogger("LawLingo.Intelligence.Citation")


class CitationIntelligenceModule:
    """
    Citation Intelligence & Precedent Resolution Engine for LawLingo.
    """

    def __init__(
        self,
        extractor: Optional[LegalCitationExtractor] = None,
        source_lookup_path: str = "data/processed/source_lookup.parquet",
    ):
        self.source_lookup_path = source_lookup_path
        self.extractor = extractor or LegalCitationExtractor(auto_load_matcher=True)
        self.matcher = self.extractor.matcher or CitationMatcher(source_lookup_path=source_lookup_path)
        self._load_corpus_metadata()

    def _load_corpus_metadata(self):
        """Loads fast lookup table for document metadata."""
        try:
            table = pq.read_table(self.source_lookup_path)
            rows = table.to_pylist()
            self.corpus_docs: Dict[str, Dict[str, Any]] = {
                r["document_key"]: r for r in rows if r.get("document_key")
            }
            logger.info(f"Loaded {len(self.corpus_docs)} documents into CitationIntelligence index.")
        except Exception as e:
            logger.warning(f"Could not load source lookup from {self.source_lookup_path}: {e}")
            self.corpus_docs = {}

    def extract_and_resolve_citations(
        self,
        text: str,
        source_document_key: str,
        paragraphs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Extracts, classifies, and resolves all legal citations in a judgment.

        Parameters:
            text: Full text of the judgment or text passage.
            source_document_key: Canonical identifier of the citing judgment.
            paragraphs: Optional pre-segmented paragraphs with character offsets.

        Returns:
            Dict containing resolved citations, external precedents, ambiguous citations,
            and directed citation edges.
        """
        if not text or not text.strip():
            return {
                "source_document_key": source_document_key,
                "total_citations_count": 0,
                "resolved_citations": [],
                "unresolved_external_citations": [],
                "ambiguous_citations": [],
                "directed_edges": [],
            }

        extracted_citations: List[ExtractedCitation] = self.extractor.extract(text)

        resolved_list = []
        unresolved_external_list = []
        ambiguous_list = []
        directed_edges = []

        seen_citations: Set[Tuple[int, int, str]] = set()

        for cit in extracted_citations:
            span_key = (cit.start, cit.end, cit.raw_text)
            if span_key in seen_citations:
                continue
            seen_citations.add(span_key)

            # Determine paragraph index and context snippet
            para_idx = None
            context_snippet = ""
            if paragraphs:
                for p in paragraphs:
                    if p["char_start"] <= cit.start < p["char_end"]:
                        para_idx = p["paragraph_index"]
                        # Extract 180 chars window around citation
                        c_local_start = max(0, cit.start - p["char_start"] - 60)
                        c_local_end = min(len(p["text"]), cit.end - p["char_start"] + 60)
                        context_snippet = p["text"][c_local_start:c_local_end].strip()
                        break

            if not context_snippet:
                snippet_start = max(0, cit.start - 60)
                snippet_end = min(len(text), cit.end + 60)
                context_snippet = text[snippet_start:snippet_end].strip()

            base_record = {
                "source_document_key": source_document_key,
                "citation_type": cit.citation_type,
                "subtype": cit.subtype,
                "raw_text": cit.raw_text,
                "normalized_text": cit.normalized,
                "start_char": cit.start,
                "end_char": cit.end,
                "paragraph_index": para_idx,
                "context_snippet": context_snippet,
                "confidence": 1.0,
            }

            # Filter statutory citations from case law resolution
            if cit.citation_type != "CASE_CITATION":
                continue

            # Classify Resolution Status
            if cit.match_status in (MatchStatus.MATCHED_EXACT.value, MatchStatus.MATCHED_NORMALIZED.value) and cit.matched_document_key:
                target_meta = self.corpus_docs.get(cit.matched_document_key, {})
                record = base_record.copy()
                record.update({
                    "resolution_status": "RESOLVED",
                    "target_document_key": cit.matched_document_key,
                    "target_case_name": cit.matched_case_name or target_meta.get("case_name"),
                    "target_case_id": cit.matched_case_id or target_meta.get("case_id"),
                    "target_judgment_year": target_meta.get("judgment_year"),
                    "target_court": target_meta.get("court", "Supreme Court of India"),
                    "is_intra_corpus": True,
                })
                resolved_list.append(record)

                # Create directed graph edge: source_doc -> target_doc
                directed_edges.append({
                    "edge_type": "CITES",
                    "source": source_document_key,
                    "target": cit.matched_document_key,
                    "reporter_type": cit.subtype,
                    "raw_citation": cit.raw_text,
                    "normalized_citation": cit.normalized,
                    "paragraph_index": para_idx,
                    "context_snippet": context_snippet,
                    "resolution": "RESOLVED",
                })

            elif cit.match_status == MatchStatus.AMBIGUOUS.value:
                record = base_record.copy()
                record.update({
                    "resolution_status": "AMBIGUOUS",
                    "target_document_key": None,
                    "is_intra_corpus": False,
                    "notes": "Citation reference maps to multiple candidate judgments or lacks definitive volume/page details.",
                })
                ambiguous_list.append(record)

            else:
                # Unresolved external precedent (e.g. SCC, pre-2023 SCR, AIR, High Court)
                record = base_record.copy()
                record.update({
                    "resolution_status": "UNRESOLVED_EXTERNAL_PRECEDENT",
                    "target_document_key": None,
                    "is_intra_corpus": False,
                    "reporter": cit.subtype,
                    "notes": "Authoritative external precedent outside the 2023-2025 Supreme Court indexed corpus.",
                })
                unresolved_external_list.append(record)

        return {
            "source_document_key": source_document_key,
            "total_case_citations": len(resolved_list) + len(unresolved_external_list) + len(ambiguous_list),
            "resolved_count": len(resolved_list),
            "unresolved_external_count": len(unresolved_external_list),
            "ambiguous_count": len(ambiguous_list),
            "resolved_citations": resolved_list,
            "unresolved_external_citations": unresolved_external_list,
            "ambiguous_citations": ambiguous_list,
            "directed_edges": directed_edges,
        }

    def build_corpus_citation_network(
        self,
        documents: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Builds a multi-document directed citation network across a collection of judgments.
        Extracts both forward citations (A cites B) and reverse citations (B cited by A).
        """
        all_edges = []
        in_degree: Dict[str, int] = {}
        out_degree: Dict[str, int] = {}
        citation_adjacency: Dict[str, List[str]] = {}
        cited_by_adjacency: Dict[str, List[str]] = {}

        for doc in documents:
            dkey = doc.get("document_key")
            text = doc.get("text", "")
            paras = doc.get("paragraphs")

            res = self.extract_and_resolve_citations(text, dkey, paragraphs=paras)
            edges = res["directed_edges"]
            all_edges.extend(edges)

            out_degree[dkey] = len(edges)
            citation_adjacency[dkey] = [e["target"] for e in edges]

            for e in edges:
                tgt = e["target"]
                in_degree[tgt] = in_degree.get(tgt, 0) + 1
                if tgt not in cited_by_adjacency:
                    cited_by_adjacency[tgt] = []
                cited_by_adjacency[tgt].append(dkey)

        return {
            "total_edges": len(all_edges),
            "edges": all_edges,
            "in_degree": in_degree,
            "out_degree": out_degree,
            "forward_citation_map": citation_adjacency,
            "reverse_citation_map": cited_by_adjacency,
        }

