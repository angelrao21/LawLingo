"""
Unit tests for LawLingo LegalNER BIO converter and Fast Tokenizer integration.
"""

import unittest
from transformers import AutoTokenizer
from src.annotation.ner_bio_converter import (
    convert_spans_to_bio,
    reconstruct_spans_from_bio,
    validate_character_spans,
    build_bio_label_maps,
    VALID_ENTITY_CLASSES,
)


class TestLegalNERBioConverter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Use locally cached fast tokenizer
        cls.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")

    def test_label_maps_generation(self):
        label2id, id2label = build_bio_label_maps(VALID_ENTITY_CLASSES)
        self.assertIn("O", label2id)
        self.assertEqual(label2id["O"], 0)
        self.assertIn("B-PERSON", label2id)
        self.assertIn("I-PERSON", label2id)
        self.assertIn("B-COURT", label2id)
        self.assertIn("I-COURT", label2id)
        self.assertEqual(len(label2id), len(id2label))
        # 1 (O) + 8 * 2 (B-, I-) = 17 classes
        self.assertEqual(len(label2id), 17)

    def test_validate_character_spans_valid(self):
        text = "The Supreme Court of India delivered judgment on November 20, 2023."
        spans = [
            {"start": 4, "end": 26, "label": "COURT", "text": "Supreme Court of India"},
            {"start": 49, "end": 66, "label": "DATE", "text": "November 20, 2023"},
        ]
        valid = validate_character_spans(text, spans)
        self.assertEqual(len(valid), 2)
        self.assertEqual(valid[0]["text"], "Supreme Court of India")
        self.assertEqual(valid[1]["text"], "November 20, 2023")

    def test_validate_character_spans_invalid_and_overlapping(self):
        text = "High Court whether justified"
        spans = [
            {"start": -1, "end": 5, "label": "COURT", "text": "err"},  # negative start
            {"start": 0, "end": 10, "label": "COURT", "text": "High Court"},  # valid
            {"start": 5, "end": 15, "label": "COURT", "text": "Court whet"},  # overlapping with prev
            {"start": 20, "end": 50, "label": "STATUTE", "text": "oob"},  # out of bounds
        ]
        valid = validate_character_spans(text, spans)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0]["text"], "High Court")

    def test_convert_spans_to_bio_roundtrip(self):
        text = "Appeal allowed by Justice Chandrachud under Section 420 of IPC."
        spans = [
            {"start": 18, "end": 37, "label": "PERSON", "text": "Justice Chandrachud"},
            {"start": 44, "end": 55, "label": "SECTION", "text": "Section 420"},
            {"start": 59, "end": 62, "label": "STATUTE", "text": "IPC"},
        ]
        res = convert_spans_to_bio(text, spans, self.tokenizer)
        self.assertIn("input_ids", res)
        self.assertIn("bio_tags", res)
        self.assertIn("B-PERSON", res["bio_tags"])
        self.assertIn("B-SECTION", res["bio_tags"])
        self.assertIn("B-STATUTE", res["bio_tags"])

        # Reconstruct
        reconstructed = reconstruct_spans_from_bio(
            text, res["tokens"], res["bio_tags"], res["offset_mapping"]
        )
        self.assertEqual(len(reconstructed), 3)
        self.assertEqual(reconstructed[0]["text"], "Justice Chandrachud")
        self.assertEqual(reconstructed[1]["text"], "Section 420")
        self.assertEqual(reconstructed[2]["text"], "IPC")

    def test_empty_spans(self):
        text = "This is a sentence with zero entities."
        res = convert_spans_to_bio(text, [], self.tokenizer)
        # All non-special tokens should be 'O'
        for tag in res["bio_tags"]:
            self.assertEqual(tag, "O")


if __name__ == "__main__":
    unittest.main()
