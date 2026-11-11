"""
LawLingo Legal Citation Module.

Provides deterministic citation extraction, normalization, and corpus matching
for Indian Supreme Court judgments.
"""

from src.citation.models import (
    ExtractedCitation,
    CitationType,
    CaseCitationSubtype,
    MatchStatus,
)
from src.citation.extractor import LegalCitationExtractor
from src.citation.matcher import CitationMatcher
from src.citation.normalizer import (
    normalize_neutral_citation,
    normalize_scr_citation,
    normalize_scc_citation,
    normalize_air_citation,
    normalize_statute_name,
    normalize_section_reference,
)

__all__ = [
    "LegalCitationExtractor",
    "CitationMatcher",
    "ExtractedCitation",
    "CitationType",
    "CaseCitationSubtype",
    "MatchStatus",
    "normalize_neutral_citation",
    "normalize_scr_citation",
    "normalize_scc_citation",
    "normalize_air_citation",
    "normalize_statute_name",
    "normalize_section_reference",
]

