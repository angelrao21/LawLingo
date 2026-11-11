"""
LawLingo Explainable Legal Search Engine Layer.

Exports:
- SearchExplainer
- ExplainableSearchResponse
- ExplainableJudgmentResult
- RetrievalComponentExplanation
- EntityMatchExplanation
- RhetoricalEvidenceExplanation
- CitationNetworkExplanation
- ProvenanceMetadata
- EXPLAINABLE_SEARCH_SCHEMA
"""

from src.explainability.models import (
    ExplainableSearchResponse,
    ExplainableJudgmentResult,
    RetrievalComponentExplanation,
    ParagraphEvidence,
    EntityMatchExplanation,
    RhetoricalEvidenceExplanation,
    CitationNetworkExplanation,
    ProvenanceMetadata,
)
from src.explainability.search_explainer import (
    SearchExplainer,
    clean_discourse_text,
)
from src.explainability.schema import (
    EXPLAINABLE_SEARCH_SCHEMA,
)

__all__ = [
    "SearchExplainer",
    "ExplainableSearchResponse",
    "ExplainableJudgmentResult",
    "RetrievalComponentExplanation",
    "ParagraphEvidence",
    "EntityMatchExplanation",
    "RhetoricalEvidenceExplanation",
    "CitationNetworkExplanation",
    "ProvenanceMetadata",
    "EXPLAINABLE_SEARCH_SCHEMA",
    "clean_discourse_text",
]
