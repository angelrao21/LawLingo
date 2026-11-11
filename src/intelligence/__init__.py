"""
LawLingo Legal Intelligence Layer.

Exports:
- EntityIntelligenceModule
- CitationIntelligenceModule
- RhetoricalIntelligenceModule
- LegalCaseGraph
- LegalIntelligenceService
"""

from src.intelligence.entity_intelligence import (
    EntityIntelligenceModule,
    normalize_statute_name,
    normalize_court_name,
    normalize_section_reference,
    clean_person_name,
)
from src.intelligence.citation_intelligence import (
    CitationIntelligenceModule,
)
from src.intelligence.rhetorical_intelligence import (
    RhetoricalIntelligenceModule,
    STANDARD_ROLES,
)
from src.intelligence.case_graph import (
    LegalCaseGraph,
    GraphNode,
    GraphEdge,
)
from src.intelligence.legal_intelligence_service import (
    LegalIntelligenceService,
)

__all__ = [
    "EntityIntelligenceModule",
    "CitationIntelligenceModule",
    "RhetoricalIntelligenceModule",
    "LegalCaseGraph",
    "LegalIntelligenceService",
    "normalize_statute_name",
    "normalize_court_name",
    "normalize_section_reference",
    "clean_person_name",
    "STANDARD_ROLES",
    "GraphNode",
    "GraphEdge",
]

