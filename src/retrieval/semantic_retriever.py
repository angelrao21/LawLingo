"""
semantic_retriever.py - Non-Generative Semantic Retrieval Engine for LawLingo.

Implements:
1. Dense vector embedding generation using a non-generative sentence-transformer model
   (sentence-transformers/all-MiniLM-L6-v2: 384 dimensions, L2-normalized).
2. SemanticRetriever: Vector search engine using normalized cosine similarity matrix dot products,
   chunk-level search, document-level aggregation, and exact source metadata resolution.
"""

import os
import re
import json
import hashlib
import datetime
from typing import List, Dict, Any, Optional

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer


def get_default_device() -> str:
    """Determine the optimal compute device (MPS on Apple Silicon, else CPU)."""
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def compute_file_fingerprint(filepath: str) -> str:
    """Compute SHA256 fingerprint of a file for manifest validation."""
    if not os.path.exists(filepath):
        return ""
    hasher = hashlib.sha256()
    with open(filepath, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def create_snippet(text: str, max_chars: int = 350) -> str:
    """Create a clean excerpt snippet for display without modifying source text."""
    if not text:
        return ""
    clean = re.sub(r"\s+", " ", text).strip()
    if len(clean) <= max_chars:
        return clean
    cutoff = clean[:max_chars].rfind(" ")
    if cutoff > max_chars * 0.7:
        return clean[:cutoff] + "..."
    return clean[:max_chars] + "..."


class SemanticRetriever:
    """
    Non-generative semantic retrieval engine for legal documents using dense vector embeddings.
    """

    DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
    DEFAULT_DIMENSION = 384

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        model: Optional[SentenceTransformer] = None,
        embeddings: Optional[np.ndarray] = None,
        chunk_catalog: Optional[pd.DataFrame] = None,
        source_lookup: Optional[pd.DataFrame] = None,
        manifest: Optional[Dict[str, Any]] = None,
        device: Optional[str] = None,
    ):
        self.model_name = model_name
        self._device = device or get_default_device()
        self._model = model
        self.embeddings = embeddings
        self.chunk_catalog = chunk_catalog
        self.source_lookup = source_lookup
        self.manifest = manifest or {}

        # Pre-index source lookup by document_key for O(1) metadata enrichment
        if self.source_lookup is not None and not self.source_lookup.empty:
            self._lookup_dict = self.source_lookup.set_index("document_key").to_dict("index")
        else:
            self._lookup_dict = {}

    @property
    def model(self) -> SentenceTransformer:
        """Lazily load sentence-transformer model."""
        if self._model is None:
            self._model = SentenceTransformer(self.model_name, device=self._device)
        return self._model

    @classmethod
    def build(
        cls,
        chunks_df: pd.DataFrame,
        source_lookup_df: Optional[pd.DataFrame] = None,
        model_name: str = DEFAULT_MODEL,
        batch_size: int = 128,
        device: Optional[str] = None,
        corpus_path: Optional[str] = None,
        verbose: bool = True,
    ) -> "SemanticRetriever":
        """
        Build semantic vector index from DataFrame of legal chunks.
        """
        required_cols = ["chunk_id", "document_key", "chunk_text"]
        for c in required_cols:
            if c not in chunks_df.columns:
                raise ValueError(f"Chunks DataFrame missing required column: '{c}'")

        if chunks_df["chunk_id"].duplicated().any():
            dups = chunks_df[chunks_df["chunk_id"].duplicated()]["chunk_id"].tolist()
            raise ValueError(f"Duplicate chunk_id values found: {dups[:5]}")

        valid_chunks = chunks_df.dropna(subset=["chunk_text"]).copy().reset_index(drop=True)
        if len(valid_chunks) == 0:
            raise ValueError("No valid chunks found to embed.")

        chosen_device = device or get_default_device()
        if verbose:
            print(f"Loading embedding model '{model_name}' on device '{chosen_device}'...")

        encoder = SentenceTransformer(model_name, device=chosen_device)

        texts = valid_chunks["chunk_text"].tolist()
        if verbose:
            print(f"Generating normalized embeddings for {len(texts):,} chunks (batch_size={batch_size})...")

        with torch.inference_mode():
            embeddings = encoder.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=verbose,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )

        embeddings = embeddings.astype(np.float32)

        fingerprint = compute_file_fingerprint(corpus_path) if corpus_path else ""

        manifest = {
            "build_timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "model_name": model_name,
            "embedding_dimension": int(embeddings.shape[1]),
            "normalize_embeddings": True,
            "corpus_chunks_count": int(len(valid_chunks)),
            "unique_documents_count": int(valid_chunks["document_key"].nunique()),
            "corpus_fingerprint": fingerprint,
            "device_used": chosen_device,
        }

        return cls(
            model_name=model_name,
            model=encoder,
            embeddings=embeddings,
            chunk_catalog=valid_chunks,
            source_lookup=source_lookup_df,
            manifest=manifest,
            device=chosen_device,
        )

    def save(self, index_dir: str):
        """Serialize embeddings, catalog, and manifest to disk."""
        os.makedirs(index_dir, exist_ok=True)

        emb_path = os.path.join(index_dir, "chunk_embeddings.npy")
        catalog_path = os.path.join(index_dir, "chunk_catalog.parquet")
        manifest_path = os.path.join(index_dir, "index_manifest.json")

        np.save(emb_path, self.embeddings)
        self.chunk_catalog.to_parquet(catalog_path, index=False)

        with open(manifest_path, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=2)

        print(f"Semantic index successfully saved to {index_dir}")

    @classmethod
    def load(
        cls,
        index_dir: str,
        source_lookup_path: Optional[str] = None,
        device: Optional[str] = None,
        mmap: bool = False,
    ) -> "SemanticRetriever":
        """Load serialized semantic index from disk."""
        emb_path = os.path.join(index_dir, "chunk_embeddings.npy")
        catalog_path = os.path.join(index_dir, "chunk_catalog.parquet")
        manifest_path = os.path.join(index_dir, "index_manifest.json")

        if not os.path.exists(emb_path):
            raise FileNotFoundError(f"Embeddings file not found: {emb_path}")
        if not os.path.exists(catalog_path):
            raise FileNotFoundError(f"Chunk catalog file not found: {catalog_path}")
        if not os.path.exists(manifest_path):
            raise FileNotFoundError(f"Index manifest file not found: {manifest_path}")

        with open(manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        mmap_mode = "r" if mmap else None
        embeddings = np.load(emb_path, mmap_mode=mmap_mode)

        chunk_catalog = pd.read_parquet(catalog_path)

        source_lookup = None
        if source_lookup_path and os.path.exists(source_lookup_path):
            source_lookup = pd.read_parquet(source_lookup_path)
        else:
            default_lookup = "data/processed/source_lookup.parquet"
            if os.path.exists(default_lookup):
                source_lookup = pd.read_parquet(default_lookup)

        model_name = manifest.get("model_name", cls.DEFAULT_MODEL)
        chosen_device = device or get_default_device()

        return cls(
            model_name=model_name,
            model=None,  # Loaded lazily on first query
            embeddings=embeddings,
            chunk_catalog=chunk_catalog,
            source_lookup=source_lookup,
            manifest=manifest,
            device=chosen_device,
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        mode: str = "chunk",
        agg_strategy: str = "max",
        diversify: bool = True,
        max_per_case: Optional[int] = 1,
        min_similarity: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retrieve relevant legal passages for a natural-language query using cosine similarity.

        Parameters:
            query (str): Natural-language legal query.
            top_k (int): Number of top results to return.
            mode (str): 'chunk' for passage retrieval, 'document' for aggregated case retrieval.
            agg_strategy (str): Aggregation method when mode='document' ('max', 'sum', 'mean').
            diversify (bool): Whether to diversify results across distinct court judgments (default: True).
            max_per_case (int, optional): Maximum chunks allowed per judgment in chunk mode (default: 1).
            min_similarity (float, optional): Minimum cosine similarity cutoff (e.g., 0.32) to filter out unrelated noise.

        Returns:
            List[Dict[str, Any]]: Ranked results with full source metadata.
        """
        if top_k <= 0:
            raise ValueError("top_k must be a positive integer greater than 0.")

        if not query or not isinstance(query, str) or not query.strip():
            return []

        # Encode query with inference mode
        with torch.inference_mode():
            query_vec = self.model.encode(
                [query.strip()],
                normalize_embeddings=True,
                convert_to_numpy=True,
            )[0].astype(np.float32)

        # Compute cosine similarities via dot product of normalized vectors
        scores = np.dot(self.embeddings, query_vec)

        if min_similarity is not None and min_similarity > 0.0:
            valid_indices = np.where(scores >= min_similarity)[0]
            if len(valid_indices) == 0:
                return []

        if mode == "document":
            return self._aggregate_document_results(scores, top_k, agg_strategy)

        # Chunk-level ranking with deterministic tie-breaking: (-score, chunk_id)
        candidate_catalog = self.chunk_catalog.copy()
        candidate_catalog["score"] = scores

        if min_similarity is not None and min_similarity > 0.0:
            candidate_catalog = candidate_catalog[candidate_catalog["score"] >= min_similarity]
            if len(candidate_catalog) == 0:
                return []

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
        top_k: int,
        agg_strategy: str = "max",
    ) -> List[Dict[str, Any]]:
        """Group scored chunks by judgment and rank cases."""
        candidate_df = self.chunk_catalog.copy()
        candidate_df["score"] = scores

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
