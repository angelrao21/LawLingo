"""
lexical_baselines.py - BoW and TF-IDF Retrieval Baselines for LawLingo Phase 3.

Provides genuine, deterministic Bag-of-Words (CountVectorizer) and TF-IDF (TfidfVectorizer)
retrieval baselines over the same 70,711-chunk legal corpus used by BM25 and SBERT.
Supports temporal filtering (preventing future-case retrieval) and top-K unique judgment output.
"""

import datetime
import os
import time
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.preprocessing import normalize

from src.retrieval.bm25_retriever import create_snippet, legal_tokenize
from src.retrieval.temporal_and_enrichment import (
    extract_statutes_and_sections,
    format_enriched_judgment,
    is_prior_or_same_date,
    parse_legal_date,
)


class LexicalBaselineRetriever:
    """
    BoW or TF-IDF cosine-similarity retriever over the LawLingo chunk catalog.
    """

    def __init__(
        self,
        mode: str = "tfidf",
        chunk_catalog: Optional[pd.DataFrame] = None,
        source_lookup: Optional[pd.DataFrame] = None,
        max_features: int = 50000,
    ):
        if mode not in ("bow", "tfidf"):
            raise ValueError(f"mode must be 'bow' or 'tfidf', got '{mode}'")
        self.mode = mode
        self.chunk_catalog = chunk_catalog
        self.source_lookup = source_lookup
        self.max_features = max_features

        if self.source_lookup is not None and not self.source_lookup.empty:
            self._lookup_dict = self.source_lookup.set_index("document_key").to_dict("index")
        else:
            self._lookup_dict = {}

        self.vectorizer = None
        self.doc_matrix = None
        if self.chunk_catalog is not None and not self.chunk_catalog.empty:
            self._fit_index()

    def _fit_index(self) -> None:
        texts = self.chunk_catalog["chunk_text"].fillna("").tolist()
        if self.mode == "tfidf":
            self.vectorizer = TfidfVectorizer(
                tokenizer=legal_tokenize,
                token_pattern=None,
                max_features=self.max_features,
                sublinear_tf=True,
                min_df=2,
            )
            self.doc_matrix = self.vectorizer.fit_transform(texts)
        else:
            self.vectorizer = CountVectorizer(
                tokenizer=legal_tokenize,
                token_pattern=None,
                max_features=self.max_features,
                min_df=2,
            )
            raw_mat = self.vectorizer.fit_transform(texts)
            self.doc_matrix = normalize(raw_mat, norm="l2", axis=1)

    @classmethod
    def load_from_catalog(
        cls,
        mode: str = "tfidf",
        catalog_path: str = "data/indexes/bm25/chunk_catalog.parquet",
        source_lookup_path: str = "data/processed/source_lookup.parquet",
        max_features: int = 50000,
    ) -> "LexicalBaselineRetriever":
        if not os.path.exists(catalog_path):
            raise FileNotFoundError(f"Chunk catalog not found: {catalog_path}")
        chunk_catalog = pd.read_parquet(catalog_path)
        source_lookup = pd.read_parquet(source_lookup_path) if os.path.exists(source_lookup_path) else None
        return cls(
            mode=mode,
            chunk_catalog=chunk_catalog,
            source_lookup=source_lookup,
            max_features=max_features,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        query_date: Optional[str] = None,
        candidate_depth: int = 200,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve top-K unique judgments ranked by BoW or TF-IDF cosine similarity.
        """
        if not query or not query.strip() or self.doc_matrix is None:
            return []

        max_date: Optional[datetime.date] = parse_legal_date(query_date) if query_date else None
        q_vec = self.vectorizer.transform([query.strip()])
        if self.mode == "bow":
            q_vec = normalize(q_vec, norm="l2", axis=1)

        scores = (self.doc_matrix @ q_vec.T).toarray().ravel()
        if scores.size == 0 or np.max(scores) <= 0:
            return []

        depth = min(max(candidate_depth, top_k * 10), len(scores))
        top_indices = np.argpartition(scores, -depth)[-depth:]
        top_indices = top_indices[np.argsort(scores[top_indices])[::-1]]

        query_signals = extract_statutes_and_sections(query)
        seen_docs = set()
        results: List[Dict[str, Any]] = []

        for idx in top_indices:
            sc = float(scores[idx])
            if sc <= 0:
                break
            row = self.chunk_catalog.iloc[int(idx)]
            doc_key = str(row["document_key"])
            if doc_key in seen_docs:
                continue

            meta = self._lookup_dict.get(doc_key, {})
            if not is_prior_or_same_date(meta.get("decision_date"), meta.get("judgment_year"), max_date):
                continue

            seen_docs.add(doc_key)
            base_res = {
                "rank": len(results) + 1,
                "score": sc,
                "document_key": doc_key,
                "chunk_id": str(row["chunk_id"]),
                "page_start": int(row["page_start"]) if pd.notna(row.get("page_start")) else None,
                "page_end": int(row["page_end"]) if pd.notna(row.get("page_end")) else None,
                "snippet": create_snippet(str(row["chunk_text"])),
                "case_name": meta.get("case_name", doc_key),
                "citation": meta.get("citation", ""),
                "judgment_year": int(meta["judgment_year"]) if pd.notna(meta.get("judgment_year")) else None,
                "decision_date": meta.get("decision_date", ""),
                "court": meta.get("court", "Supreme Court of India"),
                "retriever": self.mode,
            }
            results.append(
                format_enriched_judgment(
                    base_result=base_res,
                    query_signals=query_signals,
                    score=sc,
                    score_breakdown={f"{self.mode}_cosine": round(sc, 6)},
                )
            )
            if len(results) >= top_k:
                break

        return results
