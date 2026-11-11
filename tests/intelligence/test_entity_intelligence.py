"""
tests/intelligence/test_entity_intelligence.py - Unit tests for Entity Intelligence Module.
"""

import unittest
from src.intelligence.entity_intelligence import (
    EntityIntelligenceModule,
    normalize_statute_name,
    normalize_court_name,
    normalize_section_reference,
    clean_person_name,
)


class TestEntityIntelligence(unittest.TestCase):
    def setUp(self):
        self.module = EntityIntelligenceModule()

    def test_statute_normalization(self):
        self.assertEqual(normalize_statute_name("IPC"), "Indian Penal Code, 1860")
        self.assertEqual(normalize_statute_name("i.p.c."), "Indian Penal Code, 1860")
        self.assertEqual(normalize_statute_name("CrPC"), "Code of Criminal Procedure, 1973")
        self.assertEqual(normalize_statute_name("Cr.P.C."), "Code of Criminal Procedure, 1973")
        self.assertEqual(normalize_statute_name("CPC"), "Code of Civil Procedure, 1908")
        self.assertEqual(normalize_statute_name("Constitution of India"), "Constitution of India")
        self.assertEqual(normalize_statute_name("PMLA"), "Prevention of Money Laundering Act, 2002")
        self.assertEqual(normalize_statute_name("HMA"), "Hindu Marriage Act, 1955")
        self.assertEqual(normalize_statute_name("Arbitration Act"), "Arbitration and Conciliation Act, 1996")
        self.assertEqual(normalize_statute_name("Unknown Local Act"), "Unknown Local Act")

    def test_court_normalization(self):
        self.assertEqual(normalize_court_name("Supreme Court"), "Supreme Court of India")
        self.assertEqual(normalize_court_name("Apex Court"), "Supreme Court of India")
        self.assertEqual(normalize_court_name("Hon'ble Supreme Court of India"), "Supreme Court of India")
        self.assertEqual(normalize_court_name("Delhi High Court"), "High Court of Delhi")
        self.assertEqual(normalize_court_name("High Court of Bombay"), "High Court of Bombay")
        self.assertEqual(normalize_court_name("Court of Session"), "Court of Session")

    def test_section_normalization(self):
        self.assertEqual(normalize_section_reference("u/s 482"), "Section 482")
        self.assertEqual(normalize_section_reference("Sec. 482"), "Section 482")
        self.assertEqual(normalize_section_reference("Section 438"), "Section 438")
        self.assertEqual(normalize_section_reference("Section 498-A"), "Section 498A")
        self.assertEqual(normalize_section_reference("Sec. 498A"), "Section 498A")
        self.assertEqual(normalize_section_reference("Article 21"), "Article 21")
        self.assertEqual(normalize_section_reference("Art. 32"), "Article 32")
        self.assertEqual(normalize_section_reference("Art 226"), "Article 226")

    def test_clean_person_name(self):
        self.assertEqual(clean_person_name("Mr. Arvind Kejriwal"), "Arvind Kejriwal")
        self.assertEqual(clean_person_name("Justice B.V. Nagarathna, J."), "B.V. Nagarathna")
        self.assertEqual(clean_person_name("Dr. Abhishek Manu Singhvi"), "Abhishek Manu Singhvi")
        self.assertEqual(clean_person_name("Shri Shajan Skaria"), "Shajan Skaria")
        self.assertEqual(clean_person_name("Priya Indoria"), "Priya Indoria")

    def test_process_entities_categorization_and_provenance(self):
        raw_entities = [
            {"label": "STATUTE", "text": "IPC", "start_char": 10, "end_char": 13, "confidence": 0.95, "source": "neural_ner"},
            {"label": "SECTION", "text": "u/s 482", "start_char": 20, "end_char": 27, "confidence": 0.98, "source": "neural_ner"},
            {"label": "COURT", "text": "Apex Court", "start_char": 35, "end_char": 45, "confidence": 0.99, "source": "neural_ner"},
            {"label": "PERSON", "text": "Mr. Priya Indoria", "start_char": 50, "end_char": 67, "confidence": 0.92, "source": "neural_ner"},
            {"label": "ORGANIZATION", "text": "CBI", "start_char": 70, "end_char": 73, "confidence": 0.99, "source": "neural_ner"},
            {"label": "CASE_CITATION", "text": "2023 INSC 1008", "start_char": 80, "end_char": 94, "confidence": 1.0, "source": "citation_extractor"},
        ]
        res = self.module.process_entities(raw_entities, document_key="2023_INSC_1008")

        self.assertEqual(res["document_key"], "2023_INSC_1008")
        self.assertEqual(res["total_entities_count"], 6)

        by_cat = res["entities_by_category"]
        self.assertEqual(by_cat["STATUTE"][0]["normalized_text"], "Indian Penal Code, 1860")
        self.assertEqual(by_cat["SECTION"][0]["normalized_text"], "Section 482")
        self.assertEqual(by_cat["COURT"][0]["normalized_text"], "Supreme Court of India")
        self.assertEqual(by_cat["PERSON"][0]["normalized_text"], "Priya Indoria")
        self.assertEqual(by_cat["ORGANIZATION"][0]["normalized_text"], "CBI")
        self.assertEqual(by_cat["CASE_CITATION"][0]["verification_status"], "DETERMINISTIC")
        self.assertEqual(by_cat["STATUTE"][0]["verification_status"], "MODEL_PREDICTION_UNVERIFIED")

    def test_link_sections_to_statutes(self):
        doc_text = "The applicant filed an application under Section 482 of the Code of Criminal Procedure, 1973 for quashing."
        sections = [{"start_char": 40, "end_char": 51, "raw_text": "Section 482", "normalized_text": "Section 482"}]
        statutes = [{"start_char": 59, "end_char": 94, "raw_text": "Code of Criminal Procedure, 1973", "normalized_text": "Code of Criminal Procedure, 1973"}]

        linked = self.module.link_sections_to_statutes(sections, statutes, doc_text)
        self.assertEqual(len(linked), 1)
        self.assertEqual(linked[0]["parent_statute"], "Code of Criminal Procedure, 1973")
        self.assertEqual(linked[0]["statute_linkage"], "DETERMINISTIC_PROXIMITY")


if __name__ == "__main__":
    unittest.main()

