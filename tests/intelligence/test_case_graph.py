"""
tests/intelligence/test_case_graph.py - Unit tests for Legal Case Graph representation.
"""

import unittest
from src.intelligence.case_graph import LegalCaseGraph


class TestLegalCaseGraph(unittest.TestCase):
    def setUp(self):
        self.graph = LegalCaseGraph()

    def test_add_case_and_court(self):
        node = self.graph.add_case(
            document_key="2023_INSC_1008",
            case_title="Priya Indoria v. State of Karnataka",
            metadata={"judgment_year": 2023, "court": "Supreme Court of India"},
        )
        self.assertEqual(node.id, "case:2023_INSC_1008")
        self.assertIn("case:2023_INSC_1008", self.graph.nodes)
        self.assertIn("court:supreme_court_of_india", self.graph.nodes)

        # Check edge
        edges = [e for e in self.graph.edges if e.edge_type == "DECIDED_BY_COURT"]
        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0].source, "case:2023_INSC_1008")
        self.assertEqual(edges[0].target, "court:supreme_court_of_india")

    def test_add_party_and_statute(self):
        self.graph.add_case("2024_INSC_669", "Dhanraj Aswani v. Mulchandani")
        self.graph.add_party_or_organization("Dhanraj Aswani", "PERSON", "2024_INSC_669", role="APPELLANT")
        self.graph.add_statute_and_section("Code of Criminal Procedure, 1973", "Section 438", "2024_INSC_669")

        self.assertIn("party:dhanraj_aswani", self.graph.nodes)
        self.assertIn("statute:code_of_criminal_procedure,_1973", self.graph.nodes)
        self.assertIn("section:code_of_criminal_procedure,_1973_section_438", self.graph.nodes)

        cases_with_stat = self.graph.get_cases_referencing_statute("Code of Criminal Procedure, 1973")
        self.assertIn("2024_INSC_669", cases_with_stat)

    def test_directed_citation_edges(self):
        self.graph.add_case("2024_INSC_7", "Vivek Kaisth v. State")
        self.graph.add_case("2023_INSC_1007", "Prior Target Precedent")

        self.graph.add_citation_relationship(
            source_document_key="2024_INSC_7",
            target_document_key="2023_INSC_1007",
            citation_details={"subtype": "NEUTRAL", "raw_text": "2023 INSC 1007"},
        )

        cited = self.graph.get_citations_made_by("2024_INSC_7")
        self.assertEqual(len(cited), 1)
        self.assertEqual(cited[0]["target_case_key"], "2023_INSC_1007")

        citing = self.graph.get_citing_cases("2023_INSC_1007")
        self.assertEqual(len(citing), 1)
        self.assertEqual(citing[0]["citing_case_key"], "2024_INSC_7")

    def test_case_subgraph_and_serialization(self):
        self.graph.add_case("2023_INSC_1008", "Priya Indoria")
        self.graph.add_party_or_organization("State of Karnataka", "ORGANIZATION", "2023_INSC_1008")
        self.graph.add_paragraph("2023_INSC_1008", 0, "FACTS", 0.95, "Appellant filed plea...", 0, 100)

        subgraph = self.graph.get_case_subgraph("2023_INSC_1008")
        self.assertGreaterEqual(subgraph["total_connected_nodes"], 3)
        self.assertGreaterEqual(subgraph["total_connected_edges"], 2)

        data = self.graph.to_dict()
        self.assertIn("node_count", data)
        self.assertIn("edge_count", data)

        d3_net = self.graph.to_d3_network()
        self.assertIn("nodes", d3_net)
        self.assertIn("links", d3_net)


if __name__ == "__main__":
    unittest.main()

