"""
Unit tests for LawLingo Deterministic Legal Citation Extraction & Matching Module.
"""

import unittest
from src.citation import (
    LegalCitationExtractor,
    CitationMatcher,
    CitationType,
    CaseCitationSubtype,
    MatchStatus,
)


class TestLegalCitationExtractor(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.matcher = CitationMatcher()
        cls.extractor = LegalCitationExtractor(matcher=cls.matcher)

    def test_neutral_citation_extraction_and_exact_matching(self):
        text = "This matter was decided in 2023 INSC 1004 by the Supreme Court."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        cit = results[0]
        self.assertEqual(cit.citation_type, CitationType.CASE_CITATION.value)
        self.assertEqual(cit.subtype, CaseCitationSubtype.NEUTRAL.value)
        self.assertEqual(cit.raw_text, "2023 INSC 1004")
        self.assertEqual(cit.normalized, "2023 INSC 1004")
        self.assertEqual(text[cit.start:cit.end], cit.raw_text)
        # Check exact corpus match
        self.assertEqual(cit.match_status, MatchStatus.MATCHED_EXACT.value)
        self.assertEqual(cit.matched_document_key, "2023_INSC_1004")
        self.assertIn("MOTURU NALINI KANTH", cit.matched_case_name)
        self.assertEqual(cit.match_confidence, 1.0)

    def test_scr_citation_extraction_and_exact_matching(self):
        text = "Reported officially as [2023] 16 S.C.R. 644 in the Supreme Court Reports."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        cit = results[0]
        self.assertEqual(cit.citation_type, CitationType.CASE_CITATION.value)
        self.assertEqual(cit.subtype, CaseCitationSubtype.SCR.value)
        self.assertEqual(cit.raw_text, "[2023] 16 S.C.R. 644")
        self.assertEqual(cit.normalized, "[2023] 16 S.C.R. 644")
        self.assertEqual(text[cit.start:cit.end], cit.raw_text)
        # Check exact corpus match
        self.assertEqual(cit.match_status, MatchStatus.MATCHED_EXACT.value)
        self.assertEqual(cit.matched_document_key, "2023_INSC_1004")

    def test_scr_citation_variant_extraction(self):
        # Without periods: (2023) 14 SCR 813
        text = "The bench considered (2023) 14 SCR 813."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        cit = results[0]
        self.assertEqual(cit.subtype, CaseCitationSubtype.SCR.value)
        self.assertEqual(cit.normalized, "[2023] 14 S.C.R. 813")
        self.assertEqual(cit.match_status, MatchStatus.MATCHED_EXACT.value)
        self.assertEqual(cit.matched_document_key, "2023_INSC_1006")

    def test_external_precedent_scc_no_false_matching(self):
        text = "Following the landmark ruling in (2014) 15 SCC 578, the doctrine was applied."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        cit = results[0]
        self.assertEqual(cit.citation_type, CitationType.CASE_CITATION.value)
        self.assertEqual(cit.subtype, CaseCitationSubtype.SCC.value)
        self.assertEqual(cit.normalized, "(2014) 15 SCC 578")
        # Must NOT invent a match to 2023-2025 corpus
        self.assertEqual(cit.match_status, MatchStatus.NOT_IN_CORPUS.value)
        self.assertIsNone(cit.matched_document_key)
        self.assertEqual(cit.match_confidence, 0.0)

    def test_external_precedent_air_no_false_matching(self):
        text = "As observed in AIR 1967 SC 1643, legislative intent is paramount."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        cit = results[0]
        self.assertEqual(cit.subtype, CaseCitationSubtype.AIR.value)
        self.assertEqual(cit.normalized, "AIR 1967 SC 1643")
        self.assertEqual(cit.match_status, MatchStatus.NOT_IN_CORPUS.value)
        self.assertIsNone(cit.matched_document_key)

    def test_scc_online_extraction(self):
        text = "The order reported in 2023 SCC OnLine SC 255 was cited by counsel."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        cit = results[0]
        self.assertEqual(cit.subtype, CaseCitationSubtype.SCC_ONLINE.value)
        self.assertEqual(cit.normalized, "2023 SCC OnLine SC 255")

    def test_full_statute_extraction_and_normalization(self):
        text = "Arrest was made under the Prevention of Corruption Act, 1988."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        stat = results[0]
        self.assertEqual(stat.citation_type, CitationType.STATUTE.value)
        self.assertEqual(stat.normalized, "Prevention of Corruption Act, 1988")
        self.assertEqual(stat.metadata["year"], 1988)
        self.assertEqual(text[stat.start:stat.end], stat.raw_text)

    def test_statute_abbreviation_expansion(self):
        text = "Charged under PMLA and IPC."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 2)
        pmla = results[0]
        ipc = results[1]
        self.assertEqual(pmla.raw_text, "PMLA")
        self.assertEqual(pmla.normalized, "Prevention of Money Laundering Act, 2002")
        self.assertEqual(ipc.raw_text, "IPC")
        self.assertEqual(ipc.normalized, "Indian Penal Code, 1860")

    def test_constitution_of_india_extraction(self):
        text = "Basic structure doctrine under the Constitution of India."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 1)
        const = results[0]
        self.assertEqual(const.citation_type, CitationType.STATUTE.value)
        self.assertEqual(const.normalized, "Constitution of India")

    def test_section_references_and_variations(self):
        text = "Offence u/s. 13(2) r/w 13(1)(d) and Section 302."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 2)
        sec1 = results[0]
        sec2 = results[1]
        self.assertEqual(sec1.citation_type, CitationType.SECTION.value)
        self.assertEqual(sec1.normalized, "Section 13(2) r/w 13(1)(d)")
        self.assertEqual(sec2.normalized, "Section 302")

    def test_constitutional_articles_and_subclauses(self):
        text = "Remedies under Article 21, Article 39A, and Article 19(1)(a)."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0].normalized, "Article 21")
        self.assertEqual(results[1].normalized, "Article 39A")
        self.assertEqual(results[2].normalized, "Article 19(1)(a)")

    def test_order_and_rule_roman_normalization(self):
        text = "Rejection of plaint under Order VII Rule 11 and injunction under Order 39 Rule 1."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 2)
        self.assertEqual(results[0].normalized, "Order VII Rule 11")
        self.assertEqual(results[1].normalized, "Order XXXIX Rule 1")

    def test_context_linking_section_to_statute(self):
        text = "Prosecution under Section 302 of the IPC and Article 21 of the Constitution of India."
        results = self.extractor.extract(text)
        # Should extract Section 302, IPC, Article 21, Constitution of India
        self.assertEqual(len(results), 4)
        sec = results[0]
        self.assertEqual(sec.raw_text, "Section 302")
        self.assertEqual(sec.metadata.get("parent_statute"), "Indian Penal Code, 1860")
        art = results[2]
        self.assertEqual(art.raw_text, "Article 21")
        self.assertEqual(art.metadata.get("parent_statute"), "Constitution of India")

    def test_edge_cases_no_citations_and_punctuation(self):
        text = "This is a sentence discussing generic legal principles without citing any law or case."
        results = self.extractor.extract(text)
        self.assertEqual(len(results), 0)

        # Quotes and trailing punctuation
        text_punct = 'According to "Section 482", the High Court has inherent powers.'
        results_punct = self.extractor.extract(text_punct)
        self.assertEqual(len(results_punct), 1)
        self.assertEqual(results_punct[0].raw_text, "Section 482")
        self.assertEqual(text_punct[results_punct[0].start:results_punct[0].end], "Section 482")


if __name__ == "__main__":
    unittest.main()

