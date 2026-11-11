"""
src/explainability/models.py - Data models and schema for Explainable Legal Search.

Defines structured, evidence-backed explanation models:
- RetrievalComponentExplanation: BM25 and Semantic score decomposition, RRF math, token matches.
- EntityMatchExplanation: Query-matching legal entities, canonical statutes, sections, courts.
- RhetoricalEvidenceExplanation: Paragraph-level discourse roles (FACTS, ISSUES, ARGUMENTS,
  EVIDENCE, REASONING, DECISION, PROCEDURAL) with offsets and confidence.
- CitationNetworkExplanation: Precedent resolution (RESOLVED, UNRESOLVED, AMBIGUOUS),
  inter-result cross-citations, doctrinal caveats.
- ProvenanceMetadata: Exact file origins, verified character offsets, model attributions.
- ExplainableJudgmentResult & ExplainableSearchResponse: Top-level unified response.
"""

from dataclasses import dataclass, field, asdict
from typing import List, Dict, Any, Optional


@dataclass
class RetrievalComponentExplanation:
    """Decomposition of the ranking score into lexical (BM25) and dense (Semantic) contributions."""
    final_rank: int
    rrf_score: float
    rrf_k: int
    bm25_rank: Optional[int]
    bm25_score: Optional[float]
    bm25_contribution_percent: float
    query_terms_matched: List[str]
    semantic_rank: Optional[int]
    semantic_score: Optional[float]
    semantic_contribution_percent: float
    retrieval_justification: str


@dataclass
class ParagraphEvidence:
    """Paragraph-level evidence with exact character offsets, discourse role, and confidence."""
    paragraph_index: int
    primary_role: str
    confidence: float
    char_start: int
    char_end: int
    text: str
    role_distribution: Dict[str, float] = field(default_factory=dict)
    is_verified_fact: bool = False
    verification_disclaimer: str = (
        "Predicted rhetorical role for legal discourse indexing; not legally certified fact."
    )


@dataclass
class EntityMatchExplanation:
    """Detailed entity matching information."""
    query_matching_entities: List[Dict[str, Any]]
    statutes_invoked: List[Dict[str, Any]]
    sections_invoked: List[Dict[str, Any]]
    courts_mentioned: List[Dict[str, Any]]
    parties_involved: List[Dict[str, Any]]
    all_unique_entities_by_type: Dict[str, List[str]]


@dataclass
class RhetoricalEvidenceExplanation:
    """Rhetorical discourse structure and salient excerpts."""
    role_counts: Dict[str, int]
    role_percentages: Dict[str, float]
    salient_paragraphs_by_role: Dict[str, List[Dict[str, Any]]]
    ratio_decidendi_evidence: Optional[Dict[str, Any]] = None
    operative_decision_evidence: Optional[Dict[str, Any]] = None


@dataclass
class CitationNetworkExplanation:
    """Precedent citation relationships and corpus cross-links."""
    total_citations_count: int
    resolved_intra_corpus_count: int
    external_precedents_count: int
    ambiguous_count: int
    resolved_precedents: List[Dict[str, Any]]
    external_authorities: List[Dict[str, Any]]
    ambiguous_citations: List[Dict[str, Any]]
    inter_result_citations: List[Dict[str, Any]]
    doctrinal_caveat: str = (
        "Citations indicate judicial reference or precedent consideration. A citation reference "
        "does not independently establish legal relevance to the query without substantive ratio analysis."
    )


@dataclass
class ProvenanceMetadata:
    """Exact source traceability, offset verification, and model provenance."""
    document_key: str
    source_text_file: str
    offsets_verified: bool
    total_characters: int
    deterministic_components: List[str] = field(
        default_factory=lambda: [
            "BM25Okapi scoring (k1=1.5, b=0.75)",
            "Reciprocal Rank Fusion (k=60)",
            "Deterministic citation regex matching",
            "Canonical statute and section normalization",
        ]
    )
    neural_components: List[str] = field(
        default_factory=lambda: [
            "InLegalBERT LegalNER (Token Classification)",
            "InLegalBERT Rhetorical Role (Sequence Classification)",
            "all-MiniLM-L6-v2 Semantic Embeddings (Cosine Similarity)",
        ]
    )
    legal_disclaimer: str = (
        "Explainability signals combine deterministic corpus facts and statistical neural predictions. "
        "Neither search rankings nor extracted rhetorical roles constitute formal legal advice."
    )


@dataclass
class ExplainableJudgmentResult:
    """Complete, self-contained explainable search record for a single retrieved judgment."""
    rank: int
    document_key: str
    case_title: str
    metadata: Dict[str, Any]
    retrieval_explanation: RetrievalComponentExplanation
    entity_explanation: EntityMatchExplanation
    rhetorical_evidence: RhetoricalEvidenceExplanation
    citation_explanation: CitationNetworkExplanation
    provenance: ProvenanceMetadata

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ExplainableSearchResponse:
    """Top-level response bundle for an explainable legal search query."""
    query: str
    mode: str
    total_retrieved: int
    execution_profile_ms: Dict[str, float]
    query_analysis: Dict[str, Any]
    results: List[ExplainableJudgmentResult]
    inter_case_graph: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

