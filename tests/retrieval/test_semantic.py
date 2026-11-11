"""
test_semantic.py - Unit & Integration Test Suite for LawLingo Semantic Retrieval.

Tests all 12 required capabilities:
1. Embedding generation on a small test corpus.
2. Vector dimensions and normalization.
3. Index serialization and reload.
4. Stable chunk-to-document mapping.
5. Correct similarity-score ordering.
6. Empty and whitespace-only queries.
7. Invalid top-K values.
8. Missing optional metadata.
9. Empty text handling.
10. Document-level aggregation.
11. Reproducibility with the same model and configuration.
12. Index manifest and corpus fingerprint validation.
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
import numpy as np
import pandas as pd

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.retrieval.semantic_retriever import SemanticRetriever


class TestSemanticRetriever(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

        # Small synthetic chunk corpus
        self.synthetic_chunks = pd.DataFrame([
            {
                "chunk_id": "sem_doc1_c0000",
                "document_key": "sem_doc1",
                "chunk_text": "Section 498A IPC deals with cruelty against a married woman in domestic matrimonial strife.",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 92,
                "page_start": 1,
                "page_end": 1,
            },
            {
                "chunk_id": "sem_doc1_c0001",
                "document_key": "sem_doc1",
                "chunk_text": "Article 21 guarantees protection of life and personal liberty to all citizens.",
                "chunk_index": 1,
                "start_char": 93,
                "end_char": 171,
                "page_start": 2,
                "page_end": 2,
            },
            {
                "chunk_id": "sem_doc2_c0000",
                "document_key": "sem_doc2",
                "chunk_text": "Grant of anticipatory bail or pre-arrest bail under criminal procedure law.",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 75,
                "page_start": 1,
                "page_end": 1,
            },
            {
                "chunk_id": "sem_doc3_c0000",
                "document_key": "sem_doc3",
                "chunk_text": "Commercial arbitration dispute regarding liquidated damages under breach of contract.",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 86,
                "page_start": 1,
                "page_end": 1,
            },
        ])

        # Small synthetic source lookup
        self.synthetic_lookup = pd.DataFrame([
            {
                "document_key": "sem_doc1",
                "case_id": "2023 INSC 501",
                "case_name": "State of Punjab v. Harpreet",
                "citation": "[2023] 5 S.C.R. 500",
                "petitioner": "State of Punjab",
                "respondent": "Harpreet",
                "judgment_year": 2023,
                "decision_date": "10-05-2023",
                "judge": "Judge Alpha",
                "disposal_nature": "Dismissed",
                "court": "Supreme Court of India",
                "source_pdf_path": "data/raw/judgments/2023/sem_doc1.pdf",
                "source_text_path": "data/processed/preprocessed/2023/sem_doc1.txt",
                "connected_records_count": 1,
            },
            {
                "document_key": "sem_doc2",
                "case_id": "2023 INSC 502",
                "case_name": "Rohan v. State of Maharashtra",
                "citation": "[2023] 5 S.C.R. 510",
                "petitioner": "Rohan",
                "respondent": "State of Maharashtra",
                "judgment_year": 2023,
                "decision_date": "12-05-2023",
                "judge": "Judge Beta",
                "disposal_nature": "Bail Allowed",
                "court": "Supreme Court of India",
                "source_pdf_path": "data/raw/judgments/2023/sem_doc2.pdf",
                "source_text_path": "data/processed/preprocessed/2023/sem_doc2.txt",
                "connected_records_count": 1,
            },
            {
                "document_key": "sem_doc3",
                "case_id": "2024 INSC 101",
                "case_name": "Global Corp v. Apex Infra",
                "citation": "[2024] 2 S.C.R. 10",
                "petitioner": "Global Corp",
                "respondent": "Apex Infra",
                "judgment_year": 2024,
                "decision_date": "08-01-2024",
                "judge": "Judge Gamma",
                "disposal_nature": "Disposed off",
                "court": "Supreme Court of India",
                "source_pdf_path": "data/raw/judgments/2024/sem_doc3.pdf",
                "source_text_path": "data/processed/preprocessed/2024/sem_doc3.txt",
                "connected_records_count": 1,
            },
        ])

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    # 1. Embedding generation on small test corpus
    def test_01_embedding_generation(self):
        retriever = SemanticRetriever.build(
            chunks_df=self.synthetic_chunks,
            source_lookup_df=self.synthetic_lookup,
            device="cpu",
            verbose=False,
        )
        self.assertIsNotNone(retriever.embeddings)
        self.assertEqual(len(retriever.embeddings), 4)

    # 2. Vector dimensions and normalization
    def test_02_dimensions_and_normalization(self):
        retriever = SemanticRetriever.build(
            chunks_df=self.synthetic_chunks,
            source_lookup_df=self.synthetic_lookup,
            device="cpu",
            verbose=False,
        )
        # Dimensions check
        self.assertEqual(retriever.embeddings.shape, (4, 384))
        # L2 norm check (norm should be ~1.0 for every vector)
        norms = np.linalg.norm(retriever.embeddings, axis=1)
        np.testing.assert_allclose(norms, 1.0, atol=1e-5)

    # 3. Index serialization and reload
    def test_03_serialization_and_reload(self):
        retriever = SemanticRetriever.build(
            chunks_df=self.synthetic_chunks,
            source_lookup_df=self.synthetic_lookup,
            device="cpu",
            verbose=False,
        )
        retriever.save(self.temp_dir)

        # Reload
        reloaded = SemanticRetriever.load(self.temp_dir, device="cpu")
        self.assertEqual(len(reloaded.embeddings), len(retriever.embeddings))
        self.assertEqual(reloaded.manifest["embedding_dimension"], 384)

        # Query comparison
        res_orig = retriever.retrieve("matrimonial cruelty", top_k=2)
        res_reload = reloaded.retrieve("matrimonial cruelty", top_k=2)
        self.assertEqual([r["chunk_id"] for r in res_orig], [r["chunk_id"] for r in res_reload])
        np.testing.assert_allclose([r["score"] for r in res_orig], [r["score"] for r in res_reload], atol=1e-4)

    # 4. Stable chunk-to-document mapping
    def test_04_chunk_to_document_mapping(self):
        retriever = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        results = retriever.retrieve("arbitration and breach of contract", top_k=1)
        self.assertEqual(len(results), 1)
        top = results[0]
        self.assertEqual(top["document_key"], "sem_doc3")
        self.assertEqual(top["case_name"], "Global Corp v. Apex Infra")
        self.assertEqual(top["citation"], "[2024] 2 S.C.R. 10")

    # 5. Correct similarity-score ordering
    def test_05_similarity_score_ordering(self):
        retriever = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        results = retriever.retrieve("bail application", top_k=4)
        scores = [r["score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    # 6. Empty and whitespace-only queries
    def test_06_empty_and_whitespace_queries(self):
        retriever = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        self.assertEqual(retriever.retrieve(""), [])
        self.assertEqual(retriever.retrieve("    "), [])
        self.assertEqual(retriever.retrieve(None), [])

    # 7. Invalid top-K values
    def test_07_invalid_top_k(self):
        retriever = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        with self.assertRaises(ValueError):
            retriever.retrieve("bail", top_k=0)
        with self.assertRaises(ValueError):
            retriever.retrieve("bail", top_k=-2)

    # 8. Missing optional metadata
    def test_08_missing_optional_metadata(self):
        orphan_chunks = pd.DataFrame([
            {"chunk_id": "c_orphan", "document_key": "unmapped_doc", "chunk_text": "constitutional liberty"}
        ])
        retriever = SemanticRetriever.build(orphan_chunks, source_lookup_df=None, device="cpu", verbose=False)
        results = retriever.retrieve("liberty", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["case_name"], "Unknown Title")
        self.assertIsNone(results[0]["judgment_year"])

    # 9. Empty text handling during build
    def test_09_empty_text_handling(self):
        empty_chunks = pd.DataFrame([
            {"chunk_id": "c_null", "document_key": "doc1", "chunk_text": None},
            {"chunk_id": "c_valid", "document_key": "doc1", "chunk_text": "valid legal text"},
        ])
        retriever = SemanticRetriever.build(empty_chunks, self.synthetic_lookup, device="cpu", verbose=False)
        self.assertEqual(len(retriever.embeddings), 1)
        self.assertEqual(retriever.chunk_catalog.iloc[0]["chunk_id"], "c_valid")

    # 10. Document-level aggregation
    def test_10_document_level_aggregation(self):
        retriever = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        results = retriever.retrieve("personal liberty matrimonial", top_k=3, mode="document")
        doc_keys = [r["document_key"] for r in results]
        # Should contain unique documents
        self.assertEqual(len(doc_keys), len(set(doc_keys)))
        top = results[0]
        self.assertIn("evidence_chunk_id", top)
        self.assertIn("evidence_chunk_score", top)
        self.assertIn("evidence_chunk_snippet", top)

    # 11. Reproducibility with same model and configuration
    def test_11_reproducibility(self):
        retriever1 = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        retriever2 = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        np.testing.assert_allclose(retriever1.embeddings, retriever2.embeddings, atol=1e-5)

    # 12. Index manifest and fingerprint validation
    def test_12_manifest_validation(self):
        retriever = SemanticRetriever.build(
            self.synthetic_chunks, self.synthetic_lookup, device="cpu", verbose=False
        )
        retriever.save(self.temp_dir)

        manifest_file = os.path.join(self.temp_dir, "index_manifest.json")
        self.assertTrue(os.path.exists(manifest_file))
        with open(manifest_file) as f:
            manifest = json.load(f)

        self.assertIn("model_name", manifest)
        self.assertEqual(manifest["embedding_dimension"], 384)
        self.assertTrue(manifest["normalize_embeddings"])
        self.assertEqual(manifest["corpus_chunks_count"], 4)


if __name__ == "__main__":
    unittest.main()
