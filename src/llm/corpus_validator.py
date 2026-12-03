"""
src/llm/corpus_validator.py - Authoritative Corpus & Citation Validator for LawLingo.

Prevents hallucinated judgments, fabricated citations, and future-case leakage
by validating every LLM-returned judgment and citation against source_lookup.parquet.
"""

import datetime
import os
import re
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from src.retrieval.temporal_and_enrichment import is_prior_or_same_date, parse_legal_date

INSC_PATTERN = re.compile(r"\b((?:19|20)\d{2})\s+INSC\s+(\d+)\b", re.IGNORECASE)


class CorpusValidator:
    """
    Validates retrieved or LLM-reranked judgments against the canonical 2,488-judgment corpus.
    """

    def __init__(self, source_lookup_path: str = "data/processed/source_lookup.parquet"):
        self.source_lookup_path = source_lookup_path
        self._lookup: Dict[str, Dict[str, Any]] = {}
        self._valid_insc_keys: Set[str] = set()
        self._load_corpus()

    def _load_corpus(self) -> None:
        if not os.path.exists(self.source_lookup_path):
            return
        df = pd.read_parquet(self.source_lookup_path)
        for _, row in df.iterrows():
            dk = str(row["document_key"])
            self._lookup[dk] = row.to_dict()
            self._valid_insc_keys.add(dk.upper())

    def is_valid_document(self, document_key: str) -> bool:
        return str(document_key) in self._lookup

    def get_canonical_record(self, document_key: str) -> Optional[Dict[str, Any]]:
        return self._lookup.get(str(document_key))

    def validate_and_filter_candidates(
        self,
        candidates: List[Dict[str, Any]],
        query_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        1. Rejects any candidate whose document_key does not exist in source_lookup.parquet.
        2. Canonicalizes case_name, citation, decision_date, judgment_year, bench, source_pdf_path.
        3. Enforces temporal constraint (decision_date <= query_date) when query_date is supplied.
        4. Deduplicates by document_key preserving order.
        """
        max_date: Optional[datetime.date] = parse_legal_date(query_date) if query_date else None
        validated: List[Dict[str, Any]] = []
        seen: Set[str] = set()

        for cand in candidates:
            dk = str(cand.get("document_key") or cand.get("case_id") or "").strip()
            if not dk or dk in seen:
                continue

            canonical = self._lookup.get(dk)
            if canonical is None:
                # Reject hallucinated or out-of-corpus judgment
                continue

            if not is_prior_or_same_date(
                canonical.get("decision_date"),
                canonical.get("judgment_year"),
                max_date,
            ):
                # Reject future judgment
                continue

            seen.add(dk)
            merged = dict(cand)
            merged["document_key"] = dk
            merged["case_name"] = canonical.get("case_name") or merged.get("case_name") or dk
            merged["citation"] = canonical.get("citation") or merged.get("citation") or dk
            merged["decision_date"] = canonical.get("decision_date") or ""
            merged["judgment_year"] = int(canonical["judgment_year"]) if pd.notna(canonical.get("judgment_year")) else None
            merged["judge"] = canonical.get("judge") or merged.get("judge") or "Supreme Court Bench"
            merged["court"] = canonical.get("court") or "Supreme Court of India"
            merged["source_pdf_path"] = canonical.get("source_pdf_path") or merged.get("source_pdf_path") or ""
            merged["corpus_verified"] = True
            validated.append(merged)

        return validated

    def validate_answer_citations(
        self,
        answer_text: str,
        retrieved_judgments: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Audit neutral INSC citations appearing in generated answer text against retrieved/corpus records.
        """
        if not answer_text:
            return {"total_insc_citations_in_text": 0, "verified_count": 0, "unverified_citations": [], "citation_validity_rate": 1.0}

        retrieved_keys = {str(j.get("document_key", "")).upper() for j in retrieved_judgments}
        found = INSC_PATTERN.findall(answer_text)
        if not found:
            return {"total_insc_citations_in_text": 0, "verified_count": 0, "unverified_citations": [], "citation_validity_rate": 1.0}

        verified = 0
        unverified = []
        for yr, num in found:
            key = f"{yr}_INSC_{num}".upper()
            if key in retrieved_keys or key in self._valid_insc_keys:
                verified += 1
            else:
                unverified.append(f"{yr} INSC {num}")

        total = len(found)
        return {
            "total_insc_citations_in_text": total,
            "verified_count": verified,
            "unverified_citations": unverified,
            "citation_validity_rate": round(verified / total, 4) if total > 0 else 1.0,
        }
