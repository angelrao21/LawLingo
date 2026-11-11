"""
LawLingo Legal Citation Models.

Defines structured data classes for extracted legal citations, statutes, and section references.
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, Any
from enum import Enum


class CitationType(str, Enum):
    CASE_CITATION = "CASE_CITATION"
    STATUTE = "STATUTE"
    SECTION = "SECTION"


class CaseCitationSubtype(str, Enum):
    NEUTRAL = "NEUTRAL"
    SCR = "SCR"
    SCC = "SCC"
    SCC_ONLINE = "SCC_ONLINE"
    AIR = "AIR"
    OTHER_REPORTER = "OTHER_REPORTER"


class MatchStatus(str, Enum):
    MATCHED_EXACT = "MATCHED_EXACT"
    MATCHED_NORMALIZED = "MATCHED_NORMALIZED"
    NOT_IN_CORPUS = "NOT_IN_CORPUS"
    AMBIGUOUS = "AMBIGUOUS"
    UNMATCHED = "UNMATCHED"


@dataclass
class ExtractedCitation:
    citation_type: str
    raw_text: str
    start: int
    end: int
    normalized: str
    subtype: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    matched_document_key: Optional[str] = None
    matched_case_name: Optional[str] = None
    matched_case_id: Optional[str] = None
    match_status: str = MatchStatus.UNMATCHED.value
    match_confidence: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "citation_type": self.citation_type,
            "subtype": self.subtype,
            "raw_text": self.raw_text,
            "start": self.start,
            "end": self.end,
            "normalized": self.normalized,
            "metadata": self.metadata,
            "matched_document_key": self.matched_document_key,
            "matched_case_name": self.matched_case_name,
            "matched_case_id": self.matched_case_id,
            "match_status": self.match_status,
            "match_confidence": self.match_confidence,
        }

