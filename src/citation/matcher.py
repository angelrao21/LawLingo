"""
LawLingo Legal Citation Corpus Matcher.

Deterministic, high-speed matching of extracted citations against canonical judgments
in data/processed/source_lookup.parquet.
Strictly avoids hallucinating or fabricating matches for external precedents.
"""

import re
from typing import Dict, Any, Optional
import pyarrow.parquet as pq

from src.citation.models import (
    ExtractedCitation,
    CitationType,
    CaseCitationSubtype,
    MatchStatus,
)


def simplify_key(s: str) -> str:
    """Strips all whitespace and punctuation, lowercases for collision-resistant indexing."""
    return re.sub(r"[\s\.,\[\]\(\)\-_/]+", "", s).lower()


class CitationMatcher:
    def __init__(self, source_lookup_path: str = "data/processed/source_lookup.parquet"):
        self.source_lookup_path = source_lookup_path
        self._loaded = False
        self.doc_key_index: Dict[str, Dict[str, Any]] = {}
        self.neutral_index: Dict[str, Dict[str, Any]] = {}
        self.scr_index: Dict[str, Dict[str, Any]] = {}
        self.total_corpus_documents = 0
        self._load_corpus()

    def _load_corpus(self):
        table = pq.read_table(self.source_lookup_path)
        rows = table.to_pylist()
        self.total_corpus_documents = len(rows)

        for r in rows:
            doc_key = r.get("document_key")
            case_id = r.get("case_id")  # e.g. '2023 INSC 1004'
            citation = r.get("citation")  # e.g. '[2023] 16 S.C.R. 644'
            case_name = r.get("case_name")

            doc_info = {
                "document_key": doc_key,
                "case_id": case_id,
                "citation": citation,
                "case_name": case_name,
                "judgment_year": r.get("judgment_year"),
                "court": r.get("court"),
            }

            if doc_key:
                self.doc_key_index[doc_key] = doc_info

            if case_id:
                # Direct match
                self.neutral_index[case_id.upper().strip()] = doc_info
                # Simplified key match
                self.neutral_index[simplify_key(case_id)] = doc_info

            if citation:
                # Direct match
                self.scr_index[citation.upper().strip()] = doc_info
                # Simplified key match
                self.scr_index[simplify_key(citation)] = doc_info

        self._loaded = True

    def match(self, citation: ExtractedCitation) -> ExtractedCitation:
        """
        Attempts deterministic match against canonical corpus judgments.
        Preserves original citation metadata and marks external precedents as NOT_IN_CORPUS.
        """
        if citation.citation_type != CitationType.CASE_CITATION.value:
            citation.match_status = "NOT_APPLICABLE"
            citation.match_confidence = 0.0
            return citation

        subtype = citation.subtype

        # 1. Neutral Citation Matching (e.g. 2023 INSC 1004)
        if subtype == CaseCitationSubtype.NEUTRAL.value:
            candidate_key = citation.normalized.upper().strip()
            simple_k = simplify_key(citation.normalized)

            doc_info = self.neutral_index.get(candidate_key) or self.neutral_index.get(simple_k)
            if not doc_info and "document_key_candidate" in citation.metadata:
                doc_info = self.doc_key_index.get(citation.metadata["document_key_candidate"])

            if doc_info:
                citation.matched_document_key = doc_info["document_key"]
                citation.matched_case_name = doc_info["case_name"]
                citation.matched_case_id = doc_info["case_id"]
                citation.match_status = MatchStatus.MATCHED_EXACT.value
                citation.match_confidence = 1.0
                return citation
            else:
                # Neutral citation not found in 2023-2025 corpus
                citation.matched_document_key = None
                citation.match_status = MatchStatus.NOT_IN_CORPUS.value
                citation.match_confidence = 0.0
                return citation

        # 2. Supreme Court Reports (SCR) Matching (e.g. [2023] 16 S.C.R. 644)
        if subtype == CaseCitationSubtype.SCR.value:
            canonical_scr = citation.normalized.upper().strip()
            simple_k = simplify_key(citation.normalized)

            doc_info = self.scr_index.get(canonical_scr) or self.scr_index.get(simple_k)
            if not doc_info and "alt_canonical" in citation.metadata:
                alt_scr = citation.metadata["alt_canonical"].upper().strip()
                doc_info = self.scr_index.get(alt_scr) or self.scr_index.get(simplify_key(alt_scr))

            if doc_info:
                citation.matched_document_key = doc_info["document_key"]
                citation.matched_case_name = doc_info["case_name"]
                citation.matched_case_id = doc_info["case_id"]
                citation.match_status = MatchStatus.MATCHED_EXACT.value
                citation.match_confidence = 1.0
                return citation
            else:
                citation.matched_document_key = None
                citation.match_status = MatchStatus.NOT_IN_CORPUS.value
                citation.match_confidence = 0.0
                return citation

        # 3. External Precedent Reporters (SCC, SCC OnLine, AIR, etc.)
        # These cite older cases or alternate commercial reporters. They do not match 2023-2025 SCR corpus keys directly.
        citation.matched_document_key = None
        citation.match_status = MatchStatus.NOT_IN_CORPUS.value
        citation.match_confidence = 0.0
        return citation

