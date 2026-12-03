"""
supervised_reranker.py - Supervised Precedent Relevance Reranker (Logistic Regression).

Trained strictly on the query-disjoint train/val splits of similarity_pairs_expanded.parquet
using genuine lexical, semantic, RRF, statutory/entity overlap, and rhetorical significance features.
Never uses LLM or external APIs.
"""

import datetime
import os
import pickle
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.retrieval.bm25_retriever import legal_tokenize
from src.retrieval.entity_rr_hybrid_retriever import (
    DEFAULT_ROLE_WEIGHTS,
    compute_entity_statute_overlap,
)
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.temporal_and_enrichment import (
    extract_statutes_and_sections,
    format_enriched_judgment,
    is_prior_or_same_date,
    parse_legal_date,
)

FEATURE_NAMES = [
    "bm25_score_norm",
    "semantic_score",
    "rrf_score_norm",
    "lexical_jaccard",
    "section_overlap",
    "statute_overlap",
    "rhetorical_weight",
]


def extract_pair_features(
    query: str,
    candidate_text: str,
    bm25_score: Optional[float],
    semantic_score: Optional[float],
    rrf_score: Optional[float],
    rhetorical_role: str = "REASONING",
) -> List[float]:
    """
    Extract deterministic pairwise relevance features for (query, candidate_passage).
    """
    q_tokens = set(legal_tokenize(query))
    c_tokens = set(legal_tokenize(candidate_text))
    jaccard = len(q_tokens & c_tokens) / max(1, len(q_tokens | c_tokens))

    q_signals = extract_statutes_and_sections(query)
    ent = compute_entity_statute_overlap(q_signals, candidate_text)

    bm25_norm = min(1.0, float(bm25_score or 0.0) / 35.0)
    sem = float(semantic_score or 0.0)
    rrf_norm = min(1.0, float(rrf_score or 0.0) / 0.04)
    role_w = DEFAULT_ROLE_WEIGHTS.get(rhetorical_role, 1.0)

    return [
        bm25_norm,
        sem,
        rrf_norm,
        jaccard,
        ent["section_overlap"],
        ent["statute_overlap"],
        role_w,
    ]


class SupervisedPrecedentReranker:
    """
    Logistic Regression supervised precedent relevance reranker over hybrid retrieval candidates.
    """

    def __init__(
        self,
        hybrid_retriever: Optional[HybridRetriever] = None,
        rhetorical_service: Optional[Any] = None,
        scaler: Optional[StandardScaler] = None,
        classifier: Optional[LogisticRegression] = None,
        feature_names: Optional[List[str]] = None,
        rrf_config: Optional[Dict[str, Any]] = None,
    ):
        self.hybrid = hybrid_retriever
        self.rr_service = rhetorical_service
        self.scaler = scaler or StandardScaler()
        self.classifier = classifier or LogisticRegression(
            C=1.0, max_iter=1000, class_weight="balanced", random_state=42
        )
        self.feature_names = feature_names or list(FEATURE_NAMES)
        self.rrf_config = rrf_config

    def fit(self, X: np.ndarray, y: np.ndarray) -> Dict[str, Any]:
        X_scaled = self.scaler.fit_transform(X)
        self.classifier.fit(X_scaled, y)
        coefs = {
            name: round(float(w), 4)
            for name, w in zip(FEATURE_NAMES, self.classifier.coef_[0])
        }
        return {"feature_coefficients": coefs, "intercept": round(float(self.classifier.intercept_[0]), 4)}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.transform(X)
        return self.classifier.predict_proba(X_scaled)[:, 1]

    def save(self, path: str = "models/reranker/precedent_logreg_reranker.pkl") -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump(
                {
                    "scaler": self.scaler,
                    "classifier": self.classifier,
                    "feature_names": FEATURE_NAMES,
                },
                f,
            )

    @classmethod
    def load(
        cls,
        path: str = "models/reranker/precedent_logreg_reranker.pkl",
        hybrid_retriever: Optional[HybridRetriever] = None,
        rhetorical_service: Optional[Any] = None,
    ) -> "SupervisedPrecedentReranker":
        with open(path, "rb") as f:
            payload = pickle.load(f)
        return cls(
            hybrid_retriever=hybrid_retriever,
            rhetorical_service=rhetorical_service,
            scaler=payload["scaler"],
            classifier=payload["classifier"],
            feature_names=payload.get("feature_names"),
            rrf_config=payload.get("rrf_config"),
        )

    def _build_tuned_rrf_candidates(self, clean_query: str, pool_k: int = 30) -> List[Dict[str, Any]]:
        from collections import defaultdict

        cfg = self.rrf_config or {"rrf_k": 40, "w_bm25": 1.2, "w_sem": 0.8}
        rrf_k = int(cfg.get("rrf_k", 40))
        w_bm25 = float(cfg.get("w_bm25", 1.2))
        w_sem = float(cfg.get("w_sem", 0.8))

        bm25_cands = self.hybrid.bm25.retrieve(clean_query, top_k=60, mode="chunk", diversify=True)
        sem_cands = self.hybrid.semantic.retrieve(clean_query, top_k=60, mode="chunk", diversify=True, min_similarity=None)

        scores: Dict[str, float] = defaultdict(float)
        meta: Dict[str, Dict[str, Any]] = {}
        bm25_map: Dict[str, float] = {}
        sem_map: Dict[str, float] = {}

        for rank, r in enumerate(bm25_cands, start=1):
            dk = r["document_key"]
            scores[dk] += w_bm25 / (rrf_k + rank)
            bm25_map[dk] = max(bm25_map.get(dk, 0.0), float(r.get("bm25_score") or r.get("score") or 0.0))
            if dk not in meta:
                meta[dk] = r

        for rank, r in enumerate(sem_cands, start=1):
            dk = r["document_key"]
            scores[dk] += w_sem / (rrf_k + rank)
            sem_map[dk] = max(sem_map.get(dk, 0.0), float(r.get("semantic_score") or r.get("score") or 0.0))
            if dk not in meta:
                meta[dk] = r

        ranked = sorted(scores.items(), key=lambda x: -x[1])[:pool_k]
        out = []
        for rank, (dk, sc) in enumerate(ranked, start=1):
            item = dict(meta[dk])
            item["rrf_score"] = sc
            item["bm25_score"] = bm25_map.get(dk, 0.0)
            item["semantic_score"] = sem_map.get(dk, 0.0)
            out.append(item)
        return out

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        candidate_depth: int = 60,
        query_date: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve candidates via HybridRetriever and rerank unique judgments using the trained LR model.
        """
        if self.hybrid is None or not query or not query.strip():
            return []

        max_date: Optional[datetime.date] = parse_legal_date(query_date) if query_date else None
        clean_query = query.strip()
        query_signals = extract_statutes_and_sections(clean_query)

        if self.rrf_config:
            candidates = self._build_tuned_rrf_candidates(clean_query, pool_k=30)
        else:
            candidates = self.hybrid.retrieve(
                query=clean_query,
                top_k=candidate_depth,
                mode="chunk",
                candidate_depth=candidate_depth,
                diversify=True,
                max_per_case=1,
                min_similarity=None,
            )

        filtered = [
            c for c in candidates
            if is_prior_or_same_date(c.get("decision_date"), c.get("judgment_year"), max_date)
        ]
        if not filtered:
            return []

        features = []
        roles = []
        uses_rank_inv = "rrf_rank_inv" in getattr(self, "feature_names", FEATURE_NAMES)
        for rank_idx, c in enumerate(filtered, start=1):
            snippet = c.get("snippet") or ""
            role = "REASONING"
            if self.rr_service is not None:
                try:
                    role = self.rr_service.predict_text(snippet[:1000]).get("predicted_role", "REASONING")
                except Exception:
                    role = "REASONING"
            roles.append(role)
            row_f = extract_pair_features(
                query=clean_query,
                candidate_text=snippet,
                bm25_score=c.get("bm25_score"),
                semantic_score=c.get("semantic_score"),
                rrf_score=c.get("rrf_score"),
                rhetorical_role=role,
            )
            if uses_rank_inv:
                row_f.append(1.0 / (1.0 + rank_idx))
            features.append(row_f)

        probs = self.predict_proba(np.array(features, dtype=np.float64))
        scored = sorted(
            zip(probs, filtered, roles),
            key=lambda x: (-float(x[0]), x[1]["document_key"]),
        )

        results = []
        for rank_idx, (prob, cand, role) in enumerate(scored[:top_k], start=1):
            base = dict(cand)
            base["rank"] = rank_idx
            base["retriever"] = "supervised_logreg_reranker"
            results.append(
                format_enriched_judgment(
                    base_result=base,
                    query_signals=query_signals,
                    score=float(prob),
                    score_breakdown={
                        "reranker_probability": round(float(prob), 6),
                        "bm25_score": cand.get("bm25_score"),
                        "semantic_score": cand.get("semantic_score"),
                        "rrf_score": cand.get("rrf_score"),
                        "rhetorical_role": role,
                    },
                    rhetorical_role=role,
                )
            )
        return results
