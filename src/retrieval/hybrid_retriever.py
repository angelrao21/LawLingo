"""
hybrid_retriever.py - Production-Quality Hybrid Legal Retriever for LawLingo.

Integrates:
1. Lexical BM25 retrieval (BM25Retriever)
2. Dense semantic retrieval (SemanticRetriever)
via Reciprocal Rank Fusion (RRF):
    RRF_score(d) = w_bm25 / (k + rank_bm25(d)) + w_semantic / (k + rank_semantic(d))

Supports:
- Chunk-level and Document-level retrieval
- Configurable candidate depth, RRF smoothing constant (k=60), and retriever weights
- Deterministic tie-breaking on score and identifier
- Full source metadata and evidence excerpt preservation
"""

import os
import sys
from typing import List, Dict, Any, Optional, Union

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.retrieval.bm25_retriever import BM25Retriever
from src.retrieval.semantic_retriever import SemanticRetriever


class HybridRetriever:
    """
    Deterministic Hybrid Legal Retriever combining BM25 and Semantic Retrieval
    using Reciprocal Rank Fusion (RRF).
    """

    DEFAULT_RRF_K = 60
    DEFAULT_W_BM25 = 1.0
    DEFAULT_W_SEMANTIC = 1.0
    DEFAULT_CANDIDATE_DEPTH_MULTIPLIER = 5
    MIN_CANDIDATE_DEPTH = 50

    def __init__(
        self,
        bm25_retriever: BM25Retriever,
        semantic_retriever: SemanticRetriever,
        rrf_k: int = DEFAULT_RRF_K,
        w_bm25: float = DEFAULT_W_BM25,
        w_semantic: float = DEFAULT_W_SEMANTIC,
    ):
        """
        Initialize HybridRetriever with instantiated BM25 and Semantic retrievers.
        """
        self.bm25 = bm25_retriever
        self.semantic = semantic_retriever
        self.rrf_k = rrf_k
        self.w_bm25 = w_bm25
        self.w_semantic = w_semantic

    @classmethod
    def load(
        cls,
        bm25_dir: str = "data/indexes/bm25",
        semantic_dir: str = "data/indexes/semantic",
        source_lookup_path: Optional[str] = "data/processed/source_lookup.parquet",
        rrf_k: int = DEFAULT_RRF_K,
        w_bm25: float = DEFAULT_W_BM25,
        w_semantic: float = DEFAULT_W_SEMANTIC,
        device: Optional[str] = None,
    ) -> "HybridRetriever":
        """
        Factory method to load both serialized indexes from disk.
        """
        if not os.path.exists(bm25_dir):
            raise FileNotFoundError(f"BM25 index directory not found: {bm25_dir}")
        if not os.path.exists(semantic_dir):
            raise FileNotFoundError(f"Semantic index directory not found: {semantic_dir}")

        bm25 = BM25Retriever.load(bm25_dir, source_lookup_path=source_lookup_path)
        semantic = SemanticRetriever.load(semantic_dir, source_lookup_path=source_lookup_path, device=device)

        return cls(
            bm25_retriever=bm25,
            semantic_retriever=semantic,
            rrf_k=rrf_k,
            w_bm25=w_bm25,
            w_semantic=w_semantic,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "chunk",
        candidate_depth: Optional[int] = None,
        rrf_k: Optional[int] = None,
        w_bm25: Optional[float] = None,
        w_semantic: Optional[float] = None,
        agg_strategy: str = "max",
        diversify: bool = True,
        max_per_case: Optional[int] = 1,
        min_similarity: Optional[float] = 0.32,
    ) -> List[Dict[str, Any]]:
        """
        Execute hybrid retrieval across BM25 and Semantic retrievers with RRF fusion.

        Parameters:
            query (str): Natural language legal query.
            top_k (int): Number of top fused results to return.
            mode (str): 'chunk' for passage retrieval, 'document' for judgment retrieval.
            candidate_depth (int, optional): Number of candidate items to fetch from each retriever.
            rrf_k (int, optional): RRF smoothing constant (default: 60).
            w_bm25 (float, optional): Weight for BM25 retriever (default: 1.0).
            w_semantic (float, optional): Weight for semantic retriever (default: 1.0).
            agg_strategy (str): Document aggregation strategy ('max', 'sum', 'mean').
            diversify (bool): Whether to diversify results across distinct court judgments (default: True).
            max_per_case (int, optional): Maximum chunks allowed per judgment in chunk mode (default: 1).
            min_similarity (float, optional): Minimum cosine similarity cutoff when BM25 has 0 matches (default: 0.32).

        Returns:
            List[Dict[str, Any]]: Ranked hybrid results with comprehensive metadata,
                                  evidence passages, component ranks, and RRF scores.
        """
        if top_k <= 0:
            raise ValueError(f"top_k must be a positive integer greater than 0, got {top_k}")

        if mode not in ("chunk", "document"):
            raise ValueError(f"mode must be either 'chunk' or 'document', got '{mode}'")

        if not query or not isinstance(query, str) or not query.strip():
            return []

        clean_query = query.strip()

        # Resolve hyperparameters
        k_const = self.rrf_k if rrf_k is None else rrf_k
        weight_bm25 = self.w_bm25 if w_bm25 is None else w_bm25
        weight_sem = self.w_semantic if w_semantic is None else w_semantic

        if candidate_depth is not None and candidate_depth <= 0:
            raise ValueError(f"candidate_depth must be a positive integer greater than 0, got {candidate_depth}")

        if candidate_depth is None:
            depth = max(top_k * self.DEFAULT_CANDIDATE_DEPTH_MULTIPLIER, self.MIN_CANDIDATE_DEPTH)
        else:
            depth = max(candidate_depth, top_k)

        # 1. Fetch raw candidate pool without single-case restriction for full rank fusion
        bm25_candidates = self.bm25.retrieve(clean_query, top_k=depth, mode=mode, agg_strategy=agg_strategy, diversify=False)
        semantic_candidates = self.semantic.retrieve(
            clean_query, top_k=depth, mode=mode, agg_strategy=agg_strategy, diversify=False, min_similarity=min_similarity
        )

        # If BM25 has 0 keyword matches and Semantic has no matches meeting the relevance threshold,
        # then no judgment in the 2023-2025 corpus relates to this query.
        if not bm25_candidates:
            if not semantic_candidates:
                return []
            if min_similarity is not None and all(c.get("score", 0.0) < min_similarity for c in semantic_candidates):
                return []

        # 2. Fuse candidate lists with native diversification
        return self._fuse_candidates(
            bm25_candidates=bm25_candidates,
            semantic_candidates=semantic_candidates,
            top_k=top_k,
            mode=mode,
            rrf_k=k_const,
            w_bm25=weight_bm25,
            w_semantic=weight_sem,
            diversify=diversify,
            max_per_case=max_per_case,
        )

    def search(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "chunk",
        candidate_depth: Optional[int] = None,
        rrf_k: Optional[int] = None,
        w_bm25: Optional[float] = None,
        w_semantic: Optional[float] = None,
        agg_strategy: str = "max",
        diversify: bool = True,
        max_per_case: Optional[int] = 1,
        min_similarity: Optional[float] = 0.32,
    ) -> List[Dict[str, Any]]:
        """Alias for retrieve() to ensure seamless API compatibility."""
        return self.retrieve(
            query=query,
            top_k=top_k,
            mode=mode,
            candidate_depth=candidate_depth,
            rrf_k=rrf_k,
            w_bm25=w_bm25,
            w_semantic=w_semantic,
            agg_strategy=agg_strategy,
            diversify=diversify,
            max_per_case=max_per_case,
            min_similarity=min_similarity,
        )

    def _fuse_candidates(
        self,
        bm25_candidates: List[Dict[str, Any]],
        semantic_candidates: List[Dict[str, Any]],
        top_k: int,
        mode: str,
        rrf_k: int,
        w_bm25: float,
        w_semantic: float,
        diversify: bool = True,
        max_per_case: Optional[int] = 1,
        min_similarity: Optional[float] = 0.32,
    ) -> List[Dict[str, Any]]:
        """
        Merge candidate lists using Reciprocal Rank Fusion with deterministic tie-breaking.
        """
        # If BM25 has 0 matches and Semantic candidates are all below relevance cutoff, return empty
        if not bm25_candidates:
            if not semantic_candidates or (min_similarity is not None and all(c.get("score", 0.0) < min_similarity for c in semantic_candidates)):
                return []

        # Key selector: 'chunk_id' for chunk mode, 'document_key' for document mode
        key_field = "chunk_id" if mode == "chunk" else "document_key"

        # Track merged items
        # item_id -> dict with aggregated scores, component metadata, etc.
        merged_items: Dict[str, Dict[str, Any]] = {}

        # 1. Ingest BM25 candidates
        seen_bm25_keys = set()
        for c in bm25_candidates:
            item_id = c.get(key_field)
            if not item_id or item_id in seen_bm25_keys:
                continue  # Prevent duplicate counting within same retriever
            seen_bm25_keys.add(item_id)

            rank = c["rank"]
            score = c.get("score")
            rrf_contrib = w_bm25 / (rrf_k + rank)

            merged_items[item_id] = {
                "item_id": item_id,
                "base_data": c,
                "bm25_rank": rank,
                "bm25_score": score,
                "semantic_rank": None,
                "semantic_score": None,
                "bm25_rrf_contribution": rrf_contrib,
                "semantic_rrf_contribution": 0.0,
                "rrf_score": rrf_contrib,
                "contributing_retrievers": ["bm25"],
            }

        # 2. Ingest Semantic candidates
        seen_sem_keys = set()
        for c in semantic_candidates:
            item_id = c.get(key_field)
            if not item_id or item_id in seen_sem_keys:
                continue  # Prevent duplicate counting within same retriever
            seen_sem_keys.add(item_id)

            rank = c["rank"]
            score = c.get("score")
            rrf_contrib = w_semantic / (rrf_k + rank)

            if item_id in merged_items:
                # Merge into existing item
                entry = merged_items[item_id]
                entry["semantic_rank"] = rank
                entry["semantic_score"] = score
                entry["semantic_rrf_contribution"] = rrf_contrib
                entry["rrf_score"] += rrf_contrib
                entry["contributing_retrievers"].append("semantic")

                # If document mode, preserve the best evidence passage
                if mode == "document":
                    # If semantic evidence chunk has higher score or bm25 evidence is missing, prioritize best evidence
                    existing_chunk_score = entry["base_data"].get("evidence_chunk_score", 0.0)
                    new_chunk_score = c.get("evidence_chunk_score", 0.0)
                    if new_chunk_score > existing_chunk_score:
                        entry["base_data"]["evidence_chunk_id"] = c.get("evidence_chunk_id")
                        entry["base_data"]["evidence_chunk_score"] = c.get("evidence_chunk_score")
                        entry["base_data"]["evidence_chunk_snippet"] = c.get("evidence_chunk_snippet")
                        entry["base_data"]["evidence_chunk_text"] = c.get("evidence_chunk_text")
                        entry["base_data"]["page_start"] = c.get("page_start")
                        entry["base_data"]["page_end"] = c.get("page_end")
            else:
                merged_items[item_id] = {
                    "item_id": item_id,
                    "base_data": c,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "semantic_rank": rank,
                    "semantic_score": score,
                    "bm25_rrf_contribution": 0.0,
                    "semantic_rrf_contribution": rrf_contrib,
                    "rrf_score": rrf_contrib,
                    "contributing_retrievers": ["semantic"],
                }

        if not merged_items:
            return []

        # 3. Deterministic sorting: (-rrf_score, item_id)
        # item_id provides unambiguous, alphabetical tie-breaking
        sorted_items = sorted(
            merged_items.values(),
            key=lambda x: (-x["rrf_score"], str(x["item_id"])),
        )

        # 4. Apply native case diversification if chunk mode
        if mode == "chunk" and diversify and max_per_case is not None and max_per_case > 0:
            selected_items = []
            skipped_items = []
            case_counts: Dict[str, int] = {}
            for item in sorted_items:
                base = item["base_data"]
                dkey = base.get("document_key") or base.get("case_id") or base.get("case_name") or item["item_id"]
                cnt = case_counts.get(dkey, 0)
                if cnt < max_per_case:
                    case_counts[dkey] = cnt + 1
                    selected_items.append(item)
                    if len(selected_items) == top_k:
                        break
                else:
                    skipped_items.append(item)

            if len(selected_items) < top_k:
                for item in skipped_items:
                    selected_items.append(item)
                    if len(selected_items) == top_k:
                        break
                selected_items.sort(key=lambda x: (-x["rrf_score"], str(x["item_id"])))
            final_items = selected_items
        else:
            final_items = sorted_items[:top_k]

        # 5. Construct final results with complete metadata
        results = []
        for rank, item in enumerate(final_items, start=1):
            base = item["base_data"].copy()

            # Assign hybrid-specific fields
            base["rank"] = rank
            base["score"] = round(float(item["rrf_score"]), 6)
            base["rrf_score"] = round(float(item["rrf_score"]), 6)
            base["bm25_rank"] = item["bm25_rank"]
            base["bm25_score"] = round(float(item["bm25_score"]), 4) if item["bm25_score"] is not None else None
            base["semantic_rank"] = item["semantic_rank"]
            base["semantic_score"] = round(float(item["semantic_score"]), 4) if item["semantic_score"] is not None else None
            base["bm25_rrf_contribution"] = round(float(item["bm25_rrf_contribution"]), 6)
            base["semantic_rrf_contribution"] = round(float(item["semantic_rrf_contribution"]), 6)
            base["contributing_retrievers"] = item["contributing_retrievers"]

            # Ensure all standard fields exist with fallback
            if "case_name" not in base or not base["case_name"]:
                base["case_name"] = "Unknown Title"
            if "court" not in base or not base["court"]:
                base["court"] = "Supreme Court of India"

            results.append(base)

        return results
