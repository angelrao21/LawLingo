"""
entity_rr_hybrid_retriever.py - Proposed Innovation for LawLingo Phase 3.

Implements Rhetorical-Role-Aware & Legal-Entity-Enhanced Hybrid Precedent Retrieval:
1. Fetches candidate passages across BM25 and SBERT without premature single-case collapse.
2. Classifies candidate passages into rhetorical roles using the fine-tuned sequence classifier
   and applies role-significance weights (prioritizing ISSUES, REASONING, DECISION, FACTS over PROCEDURAL).
3. Computes legal entity & statutory provision overlap (statutes, sections, articles, citations)
   between the query and candidate passages.
4. Fuses RRF, semantic similarity, rhetorical-role weighting, and entity/statute overlap.
5. Aggregates to top-K unique judgments with temporal filtering (no future cases) and full
   evidence enrichment (matched legal issues, statutes, supporting passages, verified citations).

Supports ablation modes: 'full', 'rr_only', 'entity_only', 'baseline_rrf'.
"""

import datetime
from collections import defaultdict
from typing import Any, Dict, List, Optional

from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.bm25_retriever import legal_tokenize
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.temporal_and_enrichment import (
    extract_statutes_and_sections,
    format_enriched_judgment,
    is_prior_or_same_date,
    parse_legal_date,
)

# Rhetorical-role significance multipliers prioritizing legally substantive passages
DEFAULT_ROLE_WEIGHTS: Dict[str, float] = {
    "ISSUES": 1.35,
    "REASONING": 1.30,
    "DECISION": 1.20,
    "FACTS": 1.10,
    "EVIDENCE": 1.10,
    "ARGUMENTS": 0.95,
    "PROCEDURAL": 0.65,
}


def compute_entity_statute_overlap(query_signals: Dict[str, set], chunk_text: str) -> Dict[str, float]:
    """
    Compute normalized overlap between query and passage for statutory sections, acts,
    and legal lexical tokens.
    """
    cand_signals = extract_statutes_and_sections(chunk_text)
    q_sec = query_signals.get("sections", set())
    q_stat = query_signals.get("statutes", set())

    sec_overlap = len(q_sec & cand_signals["sections"]) / max(1, len(q_sec)) if q_sec else 0.0
    stat_overlap = len(q_stat & cand_signals["statutes"]) / max(1, len(q_stat)) if q_stat else 0.0

    # Combined entity/statute boost in [0, 1]
    if q_sec and q_stat:
        combined = 0.6 * sec_overlap + 0.4 * stat_overlap
    elif q_sec:
        combined = sec_overlap
    elif q_stat:
        combined = stat_overlap
    else:
        combined = 0.0

    return {
        "section_overlap": round(sec_overlap, 4),
        "statute_overlap": round(stat_overlap, 4),
        "entity_boost": round(combined, 4),
    }


class EntityRhetoricalHybridRetriever:
    """
    Rhetorical-Role-Aware & Legal-Entity-Enhanced Hybrid Precedent Retriever (LLM-free).
    """

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        rhetorical_service: Optional[RhetoricalRoleInferenceService] = None,
        role_weights: Optional[Dict[str, float]] = None,
        alpha_entity: float = 0.012,
        beta_semantic: float = 0.015,
    ):
        self.hybrid = hybrid_retriever
        self.rr_service = rhetorical_service or RhetoricalRoleInferenceService(
            model_name_or_path="models/rhetorical_roles_inlegalbert/best_tuned_checkpoint"
        )
        self.role_weights = role_weights or dict(DEFAULT_ROLE_WEIGHTS)
        self.alpha_entity = alpha_entity
        self.beta_semantic = beta_semantic

    def _predict_roles_batch(self, texts: List[str]) -> List[str]:
        roles = []
        for t in texts:
            try:
                res = self.rr_service.predict_text(t[:1000])
                roles.append(res.get("predicted_role", "REASONING"))
            except Exception:
                roles.append("REASONING")
        return roles

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        candidate_depth: int = 80,
        query_date: Optional[str] = None,
        ablation: str = "full",
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-K unique prior judgments using rhetorical-role-aware and entity-enhanced fusion.

        Args:
            query: Legal query or case description.
            top_k: Number of unique judgments to return.
            candidate_depth: Number of chunk candidates to fetch from BM25 & SBERT.
            query_date: Optional query case date (e.g. '2024-06-01' or '2024') to block future cases.
            ablation: 'full' (RR + Entity), 'rr_only', 'entity_only', or 'baseline_rrf'.
        """
        if not query or not query.strip():
            return []

        max_date: Optional[datetime.date] = parse_legal_date(query_date) if query_date else None
        clean_query = query.strip()
        query_signals = extract_statutes_and_sections(clean_query)

        # Fetch chunk-level candidates without single-case collapse so multiple passages per case compete
        candidates = self.hybrid.retrieve(
            query=clean_query,
            top_k=candidate_depth,
            mode="chunk",
            candidate_depth=candidate_depth,
            diversify=False,
            max_per_case=None,
            min_similarity=None,
        )

        # Temporal filter first (never return future judgments when query_date is supplied)
        filtered = [
            c for c in candidates
            if is_prior_or_same_date(c.get("decision_date"), c.get("judgment_year"), max_date)
        ]
        if not filtered:
            return []

        # Predict rhetorical roles for candidate passages (only when needed)
        if ablation in ("full", "rr_only"):
            roles = self._predict_roles_batch([c.get("snippet", "") for c in filtered])
        else:
            roles = ["REASONING"] * len(filtered)

        # Score each passage and aggregate by unique document_key
        doc_best: Dict[str, Dict[str, Any]] = {}
        doc_passage_scores: Dict[str, List[float]] = defaultdict(list)

        for cand, role in zip(filtered, roles):
            rrf_score = float(cand.get("rrf_score") or cand.get("score") or 0.0)
            sem_score = float(cand.get("semantic_score") or 0.0)
            snippet = cand.get("snippet") or ""

            role_w = self.role_weights.get(role, 1.0) if ablation in ("full", "rr_only") else 1.0
            ent_stats = (
                compute_entity_statute_overlap(query_signals, snippet)
                if ablation in ("full", "entity_only")
                else {"section_overlap": 0.0, "statute_overlap": 0.0, "entity_boost": 0.0}
            )

            if ablation == "baseline_rrf":
                passage_score = rrf_score
            else:
                passage_score = (
                    rrf_score * role_w
                    + self.alpha_entity * ent_stats["entity_boost"]
                    + self.beta_semantic * max(0.0, sem_score) * role_w
                )

            doc_key = cand["document_key"]
            doc_passage_scores[doc_key].append(passage_score)

            if doc_key not in doc_best or passage_score > doc_best[doc_key]["passage_score"]:
                doc_best[doc_key] = {
                    "cand": cand,
                    "role": role,
                    "role_weight": role_w,
                    "passage_score": passage_score,
                    "rrf_score": rrf_score,
                    "sem_score": sem_score,
                    "ent_stats": ent_stats,
                }

        # Aggregate document score: max passage + 0.15 * second-best passage (rewards multi-passage support)
        ranked_docs = []
        for doc_key, info in doc_best.items():
            scores_sorted = sorted(doc_passage_scores[doc_key], reverse=True)
            second_bonus = 0.15 * scores_sorted[1] if len(scores_sorted) > 1 else 0.0
            final_doc_score = info["passage_score"] + second_bonus
            ranked_docs.append((final_doc_score, doc_key, info))

        ranked_docs.sort(key=lambda x: (-x[0], x[1]))

        results: List[Dict[str, Any]] = []
        for rank_idx, (final_score, doc_key, info) in enumerate(ranked_docs[:top_k], start=1):
            base = dict(info["cand"])
            base["rank"] = rank_idx
            base["retriever"] = f"entity_rr_hybrid_{ablation}"
            breakdown = {
                "rrf_score": round(info["rrf_score"], 6),
                "semantic_score": round(info["sem_score"], 6),
                "rhetorical_role": info["role"],
                "role_weight": info["role_weight"],
                "entity_boost": info["ent_stats"]["entity_boost"],
                "section_overlap": info["ent_stats"]["section_overlap"],
                "statute_overlap": info["ent_stats"]["statute_overlap"],
                "final_score": round(final_score, 6),
            }
            results.append(
                format_enriched_judgment(
                    base_result=base,
                    query_signals=query_signals,
                    score=final_score,
                    score_breakdown=breakdown,
                    rhetorical_role=info["role"],
                )
            )

        return results
