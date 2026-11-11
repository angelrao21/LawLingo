"""
test_bm25.py - Comprehensive Unit & Integration Test Suite for LawLingo BM25 Retrieval.

Tests all 15 required capabilities:
1. Index construction on a small synthetic corpus.
2. Index serialization and reload.
3. Deterministic tokenization.
4. Legal citations and section-number preservation.
5. Query normalization consistency.
6. Descending BM25 score ordering.
7. Deterministic tie handling.
8. Empty and invalid queries.
9. Invalid top-K values.
10. Missing optional metadata.
11. Chunk-to-document metadata mapping.
12. Document-level aggregation.
13. Duplicate chunk detection.
14. Index manifest validation.
15. Reproducibility across repeated builds using identical input and configuration.
"""

import os
import sys
import json
import shutil
import tempfile
import unittest
import pandas as pd
import numpy as np

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from src.retrieval.bm25_retriever import BM25Retriever, legal_tokenize


class TestBM25Retriever(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.mkdtemp()

        # Create small synthetic chunk corpus
        self.synthetic_chunks = pd.DataFrame([
            {
                "chunk_id": "doc1_c0000",
                "document_key": "doc1",
                "chunk_text": "Section 498A of IPC relates to cruelty by husband or relatives in matrimonial disputes.",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 88,
                "page_start": 1,
                "page_end": 1,
            },
            {
                "chunk_id": "doc1_c0001",
                "document_key": "doc1",
                "chunk_text": "Under Article 21 of the Constitution, right to life and personal liberty is guaranteed.",
                "chunk_index": 1,
                "start_char": 89,
                "end_char": 176,
                "page_start": 2,
                "page_end": 2,
            },
            {
                "chunk_id": "doc2_c0000",
                "document_key": "doc2",
                "chunk_text": "Principles governing regular bail and anticipatory bail under CrPC were examined in 2023 INSC 30.",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 97,
                "page_start": 1,
                "page_end": 1,
            },
            {
                "chunk_id": "doc3_c0000",
                "document_key": "doc3",
                "chunk_text": "Quashing of criminal proceedings under Section 482 CrPC in matrimonial settlement.",
                "chunk_index": 0,
                "start_char": 0,
                "end_char": 82,
                "page_start": 1,
                "page_end": 1,
            },
        ])

        # Create small synthetic source lookup
        self.synthetic_lookup = pd.DataFrame([
            {
                "document_key": "doc1",
                "case_id": "2023 INSC 101",
                "case_name": "State v. Ramesh",
                "citation": "[2023] 1 S.C.R. 100",
                "petitioner": "State",
                "respondent": "Ramesh",
                "judgment_year": 2023,
                "decision_date": "15-01-2023",
                "judge": "Judge A",
                "disposal_nature": "Appeal allowed",
                "court": "Supreme Court of India",
                "source_pdf_path": "data/raw/judgments/2023/doc1.pdf",
                "source_text_path": "data/processed/preprocessed/2023/doc1.txt",
                "connected_records_count": 1,
            },
            {
                "document_key": "doc2",
                "case_id": "2023 INSC 30",
                "case_name": "Suresh v. State",
                "citation": "[2023] 2 S.C.R. 200",
                "petitioner": "Suresh",
                "respondent": "State",
                "judgment_year": 2023,
                "decision_date": "20-02-2023",
                "judge": "Judge B",
                "disposal_nature": "Bail granted",
                "court": "Supreme Court of India",
                "source_pdf_path": "data/raw/judgments/2023/doc2.pdf",
                "source_text_path": "data/processed/preprocessed/2023/doc2.txt",
                "connected_records_count": 1,
            },
            {
                "document_key": "doc3",
                "case_id": "2024 INSC 50",
                "case_name": "Anil v. Sunita",
                "citation": "[2024] 1 S.C.R. 50",
                "petitioner": "Anil",
                "respondent": "Sunita",
                "judgment_year": 2024,
                "decision_date": "10-03-2024",
                "judge": "Judge C",
                "disposal_nature": "Quashed",
                "court": "Supreme Court of India",
                "source_pdf_path": "data/raw/judgments/2024/doc3.pdf",
                "source_text_path": "data/processed/preprocessed/2024/doc3.txt",
                "connected_records_count": 1,
            },
        ])

    def tearDown(self):
        shutil.rmtree(self.temp_dir)

    # 1. Index construction on synthetic corpus
    def test_01_index_construction(self):
        retriever = BM25Retriever.build(
            chunks_df=self.synthetic_chunks,
            source_lookup_df=self.synthetic_lookup,
            verbose=False,
        )
        self.assertIsNotNone(retriever.model)
        self.assertEqual(len(retriever.chunk_catalog), 4)

    # 2. Index serialization and reload
    def test_02_index_serialization_and_reload(self):
        retriever = BM25Retriever.build(
            chunks_df=self.synthetic_chunks,
            source_lookup_df=self.synthetic_lookup,
            verbose=False,
        )
        retriever.save(self.temp_dir)

        # Reload
        reloaded = BM25Retriever.load(self.temp_dir)
        self.assertEqual(len(reloaded.chunk_catalog), len(retriever.chunk_catalog))
        self.assertEqual(reloaded.manifest["corpus_chunks_count"], 4)

        # Query both and check identical results
        res_orig = retriever.retrieve("Section 498A cruelty", top_k=2)
        res_reload = reloaded.retrieve("Section 498A cruelty", top_k=2)
        self.assertEqual([r["chunk_id"] for r in res_orig], [r["chunk_id"] for r in res_reload])
        self.assertEqual([r["score"] for r in res_orig], [r["score"] for r in res_reload])

    # 3. Deterministic tokenization
    def test_03_deterministic_tokenization(self):
        text = "Anticipatory bail under Section 438 CrPC is granted ex-parte."
        tokens1 = legal_tokenize(text)
        tokens2 = legal_tokenize(text)
        self.assertEqual(tokens1, tokens2)
        self.assertTrue(len(tokens1) > 0)

    # 4. Legal citations and section-number preservation
    def test_04_citation_and_section_preservation(self):
        tokens = legal_tokenize("Convicted under Section 498A of IPC and Article 21, cited 2023 INSC 30.")
        self.assertIn("section_498a", tokens)
        self.assertIn("498a", tokens)
        self.assertIn("article_21", tokens)
        self.assertIn("21", tokens)
        self.assertIn("ipc", tokens)
        self.assertIn("2023_insc_30", tokens)

    # 5. Query normalization consistency
    def test_05_query_normalization_consistency(self):
        q1 = "Section 498A"
        q2 = "section 498a"
        q3 = "SECTION  498A"
        self.assertEqual(legal_tokenize(q1), legal_tokenize(q2))
        self.assertEqual(legal_tokenize(q2), legal_tokenize(q3))

    # 6. Descending BM25 score ordering
    def test_06_descending_score_ordering(self):
        retriever = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        results = retriever.retrieve("matrimonial disputes cruelty Section 498A", top_k=4)
        scores = [r["score"] for r in results]
        self.assertEqual(scores, sorted(scores, reverse=True))

    # 7. Deterministic tie handling
    def test_07_deterministic_tie_handling(self):
        # Two identical chunks with different IDs
        tied_chunks = pd.DataFrame([
            {"chunk_id": "chunk_z", "document_key": "doc1", "chunk_text": "identical legal phrase"},
            {"chunk_id": "chunk_a", "document_key": "doc1", "chunk_text": "identical legal phrase"},
        ])
        retriever = BM25Retriever.build(tied_chunks, self.synthetic_lookup, verbose=False)
        results = retriever.retrieve("identical legal phrase", top_k=2)
        # Should be ordered by chunk_id ascending when scores are tied
        self.assertEqual(results[0]["chunk_id"], "chunk_a")
        self.assertEqual(results[1]["chunk_id"], "chunk_z")

    # 8. Empty and invalid queries
    def test_08_empty_and_invalid_queries(self):
        retriever = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        self.assertEqual(retriever.retrieve(""), [])
        self.assertEqual(retriever.retrieve("   "), [])
        self.assertEqual(retriever.retrieve("... ,,, ???"), [])
        self.assertEqual(retriever.retrieve("nonexistenttermxyz123"), [])

    # 9. Invalid top-K values
    def test_09_invalid_top_k(self):
        retriever = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        with self.assertRaises(ValueError):
            retriever.retrieve("bail", top_k=0)
        with self.assertRaises(ValueError):
            retriever.retrieve("bail", top_k=-5)

    # 10. Missing optional metadata
    def test_10_missing_optional_metadata(self):
        # Chunks with missing lookup metadata
        orphan_chunks = pd.DataFrame([
            {"chunk_id": "c1", "document_key": "unmapped_doc", "chunk_text": "bail application granted"}
        ])
        retriever = BM25Retriever.build(orphan_chunks, source_lookup_df=None, verbose=False)
        results = retriever.retrieve("bail", top_k=1)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["case_name"], "Unknown Title")
        self.assertIsNone(results[0]["judgment_year"])

    # 11. Chunk-to-document metadata mapping
    def test_11_chunk_to_document_metadata_mapping(self):
        retriever = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        results = retriever.retrieve("Section 498A", top_k=1)
        self.assertEqual(len(results), 1)
        top = results[0]
        self.assertEqual(top["document_key"], "doc1")
        self.assertEqual(top["case_name"], "State v. Ramesh")
        self.assertEqual(top["citation"], "[2023] 1 S.C.R. 100")

    # 12. Document-level aggregation
    def test_12_document_level_aggregation(self):
        retriever = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        # doc1 has 2 chunks mentioning matrimonial and liberty
        results = retriever.retrieve("matrimonial liberty", top_k=5, mode="document")
        doc_keys = [r["document_key"] for r in results]
        # Should contain doc1 without duplicates
        self.assertEqual(len(doc_keys), len(set(doc_keys)))
        self.assertIn("doc1", doc_keys)
        # Has evidence chunk info
        doc1_res = next(r for r in results if r["document_key"] == "doc1")
        self.assertIn("evidence_chunk_id", doc1_res)
        self.assertTrue(doc1_res["matching_chunks_count"] >= 1)

    # 13. Duplicate chunk detection
    def test_13_duplicate_chunk_detection(self):
        duplicate_chunks = pd.DataFrame([
            {"chunk_id": "c1", "document_key": "doc1", "chunk_text": "legal text 1"},
            {"chunk_id": "c1", "document_key": "doc1", "chunk_text": "legal text 2"},
        ])
        with self.assertRaises(ValueError):
            BM25Retriever.build(duplicate_chunks, verbose=False)

    # 14. Index manifest validation
    def test_14_index_manifest_validation(self):
        retriever = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        retriever.save(self.temp_dir)

        manifest_path = os.path.join(self.temp_dir, "index_manifest.json")
        self.assertTrue(os.path.exists(manifest_path))

        with open(manifest_path) as f:
            manifest = json.load(f)

        self.assertIn("build_timestamp", manifest)
        self.assertIn("bm25_params", manifest)
        self.assertEqual(manifest["corpus_chunks_count"], 4)
        self.assertEqual(manifest["unique_documents_count"], 3)

    # 15. Reproducibility across repeated builds
    def test_15_reproducibility(self):
        retriever1 = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)
        retriever2 = BM25Retriever.build(self.synthetic_chunks, self.synthetic_lookup, verbose=False)

        res1 = retriever1.retrieve("Article 21 life liberty", top_k=3)
        res2 = retriever2.retrieve("Article 21 life liberty", top_k=3)

        self.assertEqual([r["chunk_id"] for r in res1], [r["chunk_id"] for r in res2])
        for r1, r2 in zip(res1, res2):
            self.assertAlmostEqual(r1["score"], r2["score"], places=4)


if __name__ == "__main__":
    unittest.main()
