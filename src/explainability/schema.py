"""
src/explainability/schema.py - Formal JSON Schema specification for Explainable Search Response.
"""

from typing import Dict, Any

EXPLAINABLE_SEARCH_SCHEMA: Dict[str, Any] = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "title": "ExplainableSearchResponse",
    "type": "object",
    "required": [
        "query",
        "mode",
        "total_retrieved",
        "execution_profile_ms",
        "query_analysis",
        "results",
        "inter_case_graph",
    ],
    "properties": {
        "query": {"type": "string"},
        "mode": {"type": "string", "enum": ["chunk", "document"]},
        "total_retrieved": {"type": "integer", "minimum": 0},
        "execution_profile_ms": {
            "type": "object",
            "required": ["retrieval_ms", "explanation_ms", "total_ms"],
            "properties": {
                "retrieval_ms": {"type": "number"},
                "explanation_ms": {"type": "number"},
                "total_ms": {"type": "number"},
            },
        },
        "query_analysis": {
            "type": "object",
            "properties": {
                "raw_query": {"type": "string"},
                "tokenized_terms": {"type": "array", "items": {"type": "string"}},
                "identified_sections": {"type": "array", "items": {"type": "string"}},
                "identified_statutes": {"type": "array", "items": {"type": "string"}},
            },
        },
        "results": {
            "type": "array",
            "items": {
                "type": "object",
                "required": [
                    "rank",
                    "document_key",
                    "case_title",
                    "retrieval_explanation",
                    "entity_explanation",
                    "rhetorical_evidence",
                    "citation_explanation",
                    "provenance",
                ],
                "properties": {
                    "rank": {"type": "integer", "minimum": 1},
                    "document_key": {"type": "string"},
                    "case_title": {"type": "string"},
                    "metadata": {"type": "object"},
                    "retrieval_explanation": {
                        "type": "object",
                        "required": [
                            "final_rank",
                            "rrf_score",
                            "rrf_k",
                            "bm25_contribution_percent",
                            "semantic_contribution_percent",
                            "query_terms_matched",
                            "retrieval_justification",
                        ],
                    },
                    "entity_explanation": {
                        "type": "object",
                        "required": [
                            "query_matching_entities",
                            "statutes_invoked",
                            "sections_invoked",
                        ],
                    },
                    "rhetorical_evidence": {
                        "type": "object",
                        "required": [
                            "role_counts",
                            "salient_paragraphs_by_role",
                        ],
                    },
                    "citation_explanation": {
                        "type": "object",
                        "required": [
                            "total_citations_count",
                            "resolved_intra_corpus_count",
                            "external_precedents_count",
                            "doctrinal_caveat",
                        ],
                    },
                    "provenance": {
                        "type": "object",
                        "required": [
                            "document_key",
                            "offsets_verified",
                            "deterministic_components",
                            "neural_components",
                            "legal_disclaimer",
                        ],
                    },
                },
            },
        },
        "inter_case_graph": {
            "type": "object",
            "properties": {
                "nodes": {"type": "array"},
                "edges": {"type": "array"},
            },
        },
    },
}

