"""
train_precedent_reranker.py - Train Supervised Precedent Relevance Reranker (Phase 3).

Trains LogisticRegression on query-disjoint labeled case pairs from
data/training/similarity_pairs_expanded.parquet (35 train queries / 116 pairs,
5 val queries / 22 pairs), never touching the 10 held-out test queries.
Saves models/reranker/precedent_logreg_reranker.pkl and training summary JSON.
"""

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.abspath("."))
from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.supervised_reranker import (
    FEATURE_NAMES,
    SupervisedPrecedentReranker,
    extract_pair_features,
)


def build_feature_matrix(
    df: pd.DataFrame,
    hybrid: HybridRetriever,
    rr_service: RhetoricalRoleInferenceService,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute pairwise features for each (query_text, document_key) pair by looking up
    candidate scores from BM25 & Semantic retrievers and top matching passage in the catalog.
    """
    catalog = hybrid.bm25.chunk_catalog
    doc_to_chunks: Dict[str, List[str]] = {}
    for _, row in catalog.iterrows():
        dk = str(row["document_key"])
        if dk not in doc_to_chunks:
            doc_to_chunks[dk] = []
        if len(doc_to_chunks[dk]) < 12:
            doc_to_chunks[dk].append(str(row["chunk_text"]))

    # Cache per-query retrieval pools so we don't re-query identical queries
    query_cache: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for q in df["query_text"].unique():
        cands = hybrid.retrieve(q, top_k=100, mode="chunk", candidate_depth=150, diversify=True, max_per_case=1, min_similarity=None)
        query_cache[q] = {c["document_key"]: c for c in cands}

    X_rows = []
    y_rows = []

    for _, row in df.iterrows():
        q = str(row["query_text"])
        dk = str(row["document_key"])
        grade = int(row["relevance_grade"])
        label = 1 if grade >= 1 else 0

        cand = query_cache.get(q, {}).get(dk)
        if cand is not None:
            bm25_s = cand.get("bm25_score")
            sem_s = cand.get("semantic_score")
            rrf_s = cand.get("rrf_score")
            snippet = cand.get("snippet") or ""
        else:
            # Document was outside top-100 hybrid pool: compute direct snippet & SBERT cosine
            chunks = doc_to_chunks.get(dk, [""])
            snippet = chunks[0]
            bm25_s = 0.0
            rrf_s = 0.0
            try:
                q_emb = hybrid.semantic.model.encode([q], normalize_embeddings=True)
                c_emb = hybrid.semantic.model.encode([snippet[:1000]], normalize_embeddings=True)
                sem_s = float(np.dot(q_emb[0], c_emb[0]))
            except Exception:
                sem_s = 0.0

        role = "REASONING"
        if snippet:
            try:
                role = rr_service.predict_text(snippet[:1000]).get("predicted_role", "REASONING")
            except Exception:
                role = "REASONING"

        feats = extract_pair_features(
            query=q,
            candidate_text=snippet,
            bm25_score=bm25_s,
            semantic_score=sem_s,
            rrf_score=rrf_s,
            rhetorical_role=role,
        )
        X_rows.append(feats)
        y_rows.append(label)

    return np.array(X_rows, dtype=np.float64), np.array(y_rows, dtype=np.int64)


def main():
    print("=" * 75)
    print("TRAINING SUPERVISED PRECEDENT RELEVANCE RERANKER (PHASE 3)")
    print("=" * 75)

    pairs_df = pd.read_parquet("data/training/similarity_pairs_expanded.parquet")
    train_df = pairs_df[pairs_df["split"] == "train"].reset_index(drop=True)
    val_df = pairs_df[pairs_df["split"] == "val"].reset_index(drop=True)
    test_df = pairs_df[pairs_df["split"] == "test"].reset_index(drop=True)

    print(f"Loaded query-disjoint pairs -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")

    hybrid = HybridRetriever.load("data/indexes/bm25", "data/indexes/semantic", device="cpu")
    rr_service = RhetoricalRoleInferenceService("models/rhetorical_roles_inlegalbert/best_tuned_checkpoint")

    # Train strictly on train + val (never test!)
    train_val_df = pd.concat([train_df, val_df], ignore_index=True)
    X_tr, y_tr = build_feature_matrix(train_df, hybrid, rr_service)
    X_va, y_va = build_feature_matrix(val_df, hybrid, rr_service)
    X_tv, y_tv = build_feature_matrix(train_val_df, hybrid, rr_service)
    X_te, y_te = build_feature_matrix(test_df, hybrid, rr_service)

    reranker = SupervisedPrecedentReranker(hybrid_retriever=hybrid, rhetorical_service=rr_service)
    fit_info = reranker.fit(X_tr, y_tr)

    val_probs = reranker.predict_proba(X_va)
    val_preds = (val_probs >= 0.5).astype(int)
    val_metrics = {
        "accuracy": round(float(accuracy_score(y_va, val_preds)), 4),
        "f1": round(float(f1_score(y_va, val_preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_va, val_probs)), 4) if len(set(y_va)) > 1 else None,
    }
    print(f"Val Pairwise -> Acc: {val_metrics['accuracy']} | F1: {val_metrics['f1']} | AUC: {val_metrics['roc_auc']}")

    # Refit on train+val for final model checkpoint (still 100% disjoint from test queries)
    final_fit_info = reranker.fit(X_tv, y_tv)
    test_probs = reranker.predict_proba(X_te)
    test_preds = (test_probs >= 0.5).astype(int)
    test_metrics = {
        "accuracy": round(float(accuracy_score(y_te, test_preds)), 4),
        "f1": round(float(f1_score(y_te, test_preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_te, test_probs)), 4) if len(set(y_te)) > 1 else None,
    }
    print(f"Held-out Test Pairwise -> Acc: {test_metrics['accuracy']} | F1: {test_metrics['f1']} | AUC: {test_metrics['roc_auc']}")
    print("Feature coefficients:", final_fit_info["feature_coefficients"])

    model_path = "models/reranker/precedent_logreg_reranker.pkl"
    reranker.save(model_path)

    summary = {
        "model_type": "LogisticRegression (class_weight=balanced, StandardScaler)",
        "model_path": model_path,
        "feature_names": FEATURE_NAMES,
        "splits": {
            "train_pairs": len(train_df),
            "val_pairs": len(val_df),
            "test_pairs": len(test_df),
            "train_queries": int(train_df["query_id"].nunique()),
            "val_queries": int(val_df["query_id"].nunique()),
            "test_queries": int(test_df["query_id"].nunique()),
        },
        "val_pairwise_metrics": val_metrics,
        "test_pairwise_metrics": test_metrics,
        "feature_coefficients": final_fit_info["feature_coefficients"],
        "intercept": final_fit_info["intercept"],
    }

    out_path = "data/reports/model_evaluation/reranker_training_summary.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved reranker checkpoint to {model_path} and summary to {out_path}")


if __name__ == "__main__":
    main()
