"""
bm25_retriever.py - Deterministic Legal BM25 Retriever for LawLingo.

Implements:
1. legal_tokenize(): Deterministic legal tokenizer preserving citations, sections, articles,
   abbreviations (IPC, CrPC), and hyphenated terms.
2. BM25Retriever: High-performance retrieval engine supporting chunk-level search and
   document-level aggregation with exact source metadata resolution.
"""

import os
import re
import json
import pickle
import datetime
import unicodedata
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi


def legal_tokenize(text: str) -> List[str]:
    """
    Deterministic tokenizer tailored for legal document retrieval.

    Preserves:
    - Statutory provisions: 'Section 498A' -> ['section_498a', 'section', '498a']
    - Constitutional articles: 'Article 21' -> ['article_21', 'article', '21']
    - Procedural orders/rules: 'Order VII Rule 11' -> ['order_vii', 'rule_11', ...]
    - Statutory abbreviations: 'IPC', 'CrPC', 'CPC', 'NDPS', 'PMLA', 'NI Act'
    - Neutral and reporter citations: '2023 INSC 30' -> ['2023_insc_30', '2023', 'insc', '30']
    - Hyphenated legal terms: 'inter-se', 'bona-fide', 'suo-motu', 'sub-section'
    """
    if not text or not isinstance(text, str):
        return []

    # 1. Unicode normalization and lowercasing
    norm_text = unicodedata.normalize("NFKC", text).lower()

    # 2. Normalize section, article, order, rule references
    norm_text = re.sub(r"\b(?:u/s\.?|u/s|sec\.?|section)\s*(\d+[a-z]*)", r"section_\1", norm_text)
    norm_text = re.sub(r"\b(?:art\.?|article)\s*(\d+[a-z]*)", r"article_\1", norm_text)
    norm_text = re.sub(r"\b(?:order)\s*([ivxlcdm]+|\d+)", r"order_\1", norm_text)
    norm_text = re.sub(r"\b(?:rule)\s*(\d+[a-z]*)", r"rule_\1", norm_text)
    norm_text = re.sub(r"\b(\d{4})\s*insc\s*(\d+)\b", r"\1_insc_\2", norm_text)

    # 3. Extract tokens
    token_pattern = re.compile(r"\b[a-z0-9]+(?:[-_][a-z0-9]+)+\b|\b[a-z]*\d+[a-z]*\b|\b[a-z]{2,}\b")
    raw_tokens = token_pattern.findall(norm_text)

    # 4. Emit component sub-tokens for compound tokens
    tokens = []
    for t in raw_tokens:
        tokens.append(t)
        if "_" in t or "-" in t:
            parts = re.split(r"[-_]", t)
            for p in parts:
                if len(p) > 1 or p.isdigit():
                    tokens.append(p)

    return tokens


def create_snippet(text: str, max_chars: int = 350) -> str:
    """Create a clean excerpt snippet for display without modifying source text."""
    if not text:
        return ""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean
    # Break at word boundary
    cutoff = clean[:max_chars].rfind(" ")
    if cutoff > max_chars * 0.7:
        return clean[:cutoff] + "..."
    return clean[:max_chars] + "..."


class BM25Retriever:
    """
    BM25 legal retrieval engine for chunk-level and document-level retrieval.
    """

    def __init__(
        self,
        model: Optional[BM25Okapi] = None,
        chunk_catalog: Optional[pd.DataFrame] = None,
        source_lookup: Optional[pd.DataFrame] = None,
        params: Optional[Dict[str, Any]] = None,
        manifest: Optional[Dict[str, Any]] = None,
    ):
        self.model = model
        self.chunk_catalog = chunk_catalog
        self.source_lookup = source_lookup
        self.params = params or {"k1": 1.5, "b": 0.75}
        self.manifest = manifest or {}

        # Pre-index source lookup by document_key for O(1) metadata enrichment
        if self.source_lookup is not None and not self.source_lookup.empty:
            self._lookup_dict = self.source_lookup.set_index("document_key").to_dict("index")
        else:
            self._lookup_dict = {}

    @classmethod
    def build(
        cls,
        chunks_df: pd.DataFrame,
        source_lookup_df: Optional[pd.DataFrame] = None,
        k1: float = 1.5,
        b: float = 0.75,
        verbose: bool = True,
    ) -> "BM25Retriever":
        """
        Build BM25 index from a DataFrame of legal chunks.
        """
        required_cols = ["chunk_id", "document_key", "chunk_text"]
        for c in required_cols:
            if c not in chunks_df.columns:
                raise ValueError(f"Chunks DataFrame missing required column: '{c}'")

        if chunks_df["chunk_id"].duplicated().any():
            dups = chunks_df[chunks_df["chunk_id"].duplicated()]["chunk_id"].tolist()
            raise ValueError(f"Duplicate chunk_id values found: {dups[:5]}")

        # Drop or fill null texts
        valid_chunks = chunks_df.dropna(subset=["chunk_text"]).copy().reset_index(drop=True)
        if len(valid_chunks) == 0:
            raise ValueError("No valid chunks found to index.")

        if verbose:
            print(f"Tokenizing {len(valid_chunks)} legal chunks...")

        tokenized_corpus = []
        for text in valid_chunks["chunk_text"]:
            tokenized_corpus.append(legal_tokenize(text))

        if verbose:
            print(f"Building BM25Okapi index (k1={k1}, b={b})...")

        model = BM25Okapi(tokenized_corpus, k1=k1, b=b)
        # Apply non-negative floor on IDF to avoid negative weights on high-frequency terms
        for w in model.idf:
            if model.idf[w] <= 0:
                model.idf[w] = 0.0001

        manifest = {
            "build_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "corpus_chunks_count": len(valid_chunks),
            "unique_documents_count": int(valid_chunks["document_key"].nunique()),
            "bm25_params": {"k1": k1, "b": b, "method": "BM25Okapi"},
            "tokenizer_name": "legal_deterministic_v1",
        }

        return cls(
            model=model,
            chunk_catalog=valid_chunks,
            source_lookup=source_lookup_df,
            params={"k1": k1, "b": b},
            manifest=manifest,
        )

    def save(self, index_dir: str):
        """Serialize index, catalog, and manifest to disk."""
        os.makedirs(index_dir, exist_ok=True)

        model_path = os.path.join(index_dir, "bm25_model.pkl")
        catalog_path = os.path.join(index_dir, "chunk_catalog.parquet")
        manifest_path = os.path.join(index_dir, "index_manifest.json")

        with open(model_path, "wb") as f:
            pickle.dump(self.model, f, protocol=pickle.HIGHEST_PROTOCOL)

        self.chunk_catalog.to_parquet(catalog_path, index=False)

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2)

        print(f"BM25 index successfully saved to {index_dir}")

    @classmethod
    def load(cls, index_dir: str, source_lookup_path: Optional[str] = None) -> "BM25Retriever":
        """Load serialized BM25 index from disk."""
        model_path = os.path.join(index_dir, "bm25_model.pkl")
        catalog_path = os.path.join(index_dir, "chunk_catalog.parquet")
        manifest_path = os.path.join(index_dir, "index_manifest.json")

        if not os.path.exists(model_path):
            raise FileNotFoundError(f"BM25 model file not found: {model_path}")
        if not os.path.exists(catalog_path):
            raise FileNotFoundError(f"Chunk catalog file not found: {catalog_path}")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Index manifest file not found: {manifest_path}")

        with open(model_path, "rb") as f:
            model = pickle.load(f)

        chunk_catalog = pd.read_parquet(catalog_path)

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        source_lookup = None
        if source_lookup_path and os.path.exists(source_lookup_path):
            source_lookup = pd.read_parquet(source_lookup_path)
        else:
            # Fallback to default path if available
            default_lookup = "data/processed/source_lookup.parquet"
            if os.path.exists(default_lookup):
                source_lookup = pd.read_parquet(default_lookup)

        params = manifest.get("bm25_params", {"k1": 1.5, "b": 0.75})

        return cls(
            model=model,
            chunk_catalog=chunk_catalog,
            source_lookup=source_lookup,
            params=params,
            manifest=manifest,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "chunk",
        agg_strategy: str = "max",
        diversify: bool = True,
        max_per_case: Optional[int] = 1,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant legal passages for a natural-language query.

        Parameters:
            query (str): Natural-language legal query.
            top_k (int): Number of top results to return.
            mode (str): 'chunk' for passage retrieval, 'document' for aggregated case retrieval.
            agg_strategy (str): Aggregation method when mode='document' ('max', 'sum', 'mean').
            diversify (bool): Whether to diversify results across distinct court judgments (default: True).
            max_per_case (int, optional): Maximum chunks allowed per judgment in chunk mode (default: 1).

        Returns:
            List[Dict[str, Any]]: Ranked results with full source metadata.
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer greater than 0.")

        if not query or not isinstance(query, str) or not query.strip():
            return []

        query_tokens = legal_tokenize(query)
        if not query_tokens:
            return []

        # Calculate BM25 scores
        scores = self.model.get_scores(query_tokens)

        # Filter strictly positive scores
        positive_indices = np.where(scores > 0.0)[0]
        if len(positive_indices) == 0:
            return []

        if mode == "document":
            return self._aggregate_document_results(scores, positive_indices, top_k, agg_strategy)

        # Chunk-level ranking with deterministic tie-breaking: (-score, chunk_id)
        candidate_catalog = self.chunk_catalog.iloc[positive_indices].copy()
        candidate_catalog["score"] = scores[positive_indices]

        # Sort deterministically
        candidate_catalog.sort_values(
            by=["score", "chunk_id"],
            ascending=[False, True],
            inplace=True,
        )

        if diversify and max_per_case is not None and max_per_case > 0:
            selected_rows = []
            skipped_rows = []
            case_counts: Dict[str, int] = {}
            for _, row in candidate_catalog.iterrows():
                dkey = row["document_key"]
                cnt = case_counts.get(dkey, 0)
                if cnt < max_per_case:
                    case_counts[dkey] = cnt + 1
                    selected_rows.append(row)
                    if len(selected_rows) == top_k:
                        break
                else:
                    skipped_rows.append(row)

            if len(selected_rows) < top_k:
                for row in skipped_rows:
                    selected_rows.append(row)
                    if len(selected_rows) == top_k:
                        break
                selected_rows.sort(key=lambda r: (-float(r["score"]), str(r.get("chunk_id", ""))))

            top_df = pd.DataFrame(selected_rows) if selected_rows else candidate_catalog.head(0)
        else:
            top_df = candidate_catalog.head(top_k)

        results = []
        for rank, (_, row) in enumerate(top_df.iterrows(), start=1):
            dkey = row["document_key"]
            meta = self._lookup_dict.get(dkey, {})

            chunk_text = row["chunk_text"]
            snippet = create_snippet(chunk_text, max_chars=350)

            results.append({
                "rank": rank,
                "score": round(float(row["score"]), 4),
                "chunk_id": row["chunk_id"],
                "document_key": dkey,
                "chunk_index": int(row["chunk_index"]) if pd.notna(row.get("chunk_index")) else None,
                "page_start": int(row["page_start"]) if pd.notna(row.get("page_start")) else None,
                "page_end": int(row["page_end"]) if pd.notna(row.get("page_end")) else None,
                "start_char": int(row["start_char"]) if pd.notna(row.get("start_char")) else None,
                "end_char": int(row["end_char"]) if pd.notna(row.get("end_char")) else None,
                "snippet": snippet,
                "chunk_text": chunk_text,
                "case_name": meta.get("case_name") or "Unknown Title",
                "case_id": meta.get("case_id") or "",
                "citation": meta.get("citation") or "",
                "judgment_year": int(meta["judgment_year"]) if pd.notna(meta.get("judgment_year")) else None,
                "decision_date": meta.get("decision_date") or "",
                "judge": meta.get("judge") or "",
                "disposal_nature": meta.get("disposal_nature") or "",
                "court": meta.get("court") or "Supreme Court of India",
                "source_pdf_path": meta.get("source_pdf_path") or "",
                "source_text_path": meta.get("source_text_path") or "",
            })

        return results

    def _aggregate_document_results(
        self,
        scores: np.ndarray,
        positive_indices: np.ndarray,
        top_k: int,
        agg_strategy: str = "max",
    ) -> List[Dict[str, Any]]:
        """Group scored chunks by judgment and rank cases."""
        candidate_df = self.chunk_catalog.iloc[positive_indices].copy()
        candidate_df["score"] = scores[positive_indices]

        doc_groups = candidate_df.groupby("document_key")

        doc_records = []
        for dkey, group in doc_groups:
            # Deterministic sorting within document
            group_sorted = group.sort_values(by=["score", "chunk_id"], ascending=[False, True])
            best_chunk = group_sorted.iloc[0]

            if agg_strategy == "sum":
                doc_score = group["score"].sum()
            elif agg_strategy == "mean":
                doc_score = group["score"].mean()
            else:  # default 'max'
                doc_score = best_chunk["score"]

            meta = self._lookup_dict.get(dkey, {})

            doc_records.append({
                "document_key": dkey,
                "score": float(doc_score),
                "matching_chunks_count": len(group),
                "best_chunk_id": best_chunk["chunk_id"],
                "best_chunk_score": round(float(best_chunk["score"]), 4),
                "best_chunk_snippet": create_snippet(best_chunk["chunk_text"], max_chars=350),
                "best_chunk_page_start": int(best_chunk["page_start"]) if pd.notna(best_chunk.get("page_start")) else None,
                "best_chunk_page_end": int(best_chunk["page_end"]) if pd.notna(best_chunk.get("page_end")) else None,
                "case_name": meta.get("case_name") or "Unknown Title",
                "case_id": meta.get("case_id") or "",
                "citation": meta.get("citation") or "",
                "judgment_year": int(meta["judgment_year"]) if pd.notna(meta.get("judgment_year")) else None,
                "decision_date": meta.get("decision_date") or "",
                "judge": meta.get("judge") or "",
                "disposal_nature": meta.get("disposal_nature") or "",
                "court": meta.get("court") or "Supreme Court of India",
                "source_pdf_path": meta.get("source_pdf_path") or "",
                "source_text_path": meta.get("source_text_path") or "",
            })

        df_docs = pd.DataFrame(doc_records)
        df_docs.sort_values(
            by=["score", "document_key"],
            ascending=[False, True],
            inplace=True,
        )

        top_docs = df_docs.head(top_k)

        results = []
        for rank, (_, row) in enumerate(top_docs.iterrows(), start=1):
            results.append({
                "rank": rank,
                "score": round(float(row["score"]), 4),
                "document_key": row["document_key"],
                "case_name": row["case_name"],
                "case_id": row["case_id"],
                "citation": row["citation"],
                "judgment_year": row["judgment_year"],
                "decision_date": row["decision_date"],
                "judge": row["judge"],
                "disposal_nature": row["disposal_nature"],
                "court": row["court"],
                "matching_chunks_count": int(row["matching_chunks_count"]),
                "evidence_chunk_id": row["best_chunk_id"],
                "evidence_chunk_score": row["best_chunk_score"],
                "evidence_chunk_snippet": row["best_chunk_snippet"],
                "page_start": row["best_chunk_page_start"],
                "page_end": row["best_chunk_page_end"],
                "source_pdf_path": row["source_pdf_path"],
                "source_text_path": row["source_text_path"],
            })

        return results
