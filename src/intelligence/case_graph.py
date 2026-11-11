"""
src/intelligence/case_graph.py - Case Relationship & Knowledge Layer for LawLingo.

Lightweight, production-grade relational knowledge graph representation connecting:
- Judgments (Case Nodes)
- Parties & Organizations (Entity Nodes)
- Courts (Court Nodes)
- Statutes & Sections (Statute & Section Nodes)
- Cited Judgments (Directed CITES Edges)
- Rhetorical Paragraphs (Paragraph Nodes & Role Edges)

Requires zero external database infrastructure. Fully serializable to Dict/JSON and
exportable to standard network visualization formats (D3.js / NetworkX-compatible).
"""

import json
import logging
from typing import List, Dict, Any, Optional, Set, Tuple
from dataclasses import dataclass, field, asdict

logger = logging.getLogger("LawLingo.Intelligence.Graph")


@dataclass
class GraphNode:
    id: str
    node_type: str  # 'CASE', 'PARTY', 'ORGANIZATION', 'COURT', 'STATUTE', 'SECTION', 'PARAGRAPH'
    name: str
    attributes: Dict[str, Any] = field(default_factory=dict)


@dataclass
class GraphEdge:
    source: str
    target: str
    edge_type: str  # 'CITES', 'INVOLVES_PARTY', 'DECIDED_BY_COURT', 'REFERENCES_STATUTE', 'INVOKES_SECTION', 'HAS_PARAGRAPH'
    attributes: Dict[str, Any] = field(default_factory=dict)


class LegalCaseGraph:
    """
    In-memory legal knowledge graph connecting retrieved cases, legal entities,
    statutes, citations, and rhetorical discourse units.
    """

    def __init__(self):
        self.nodes: Dict[str, GraphNode] = {}
        self.edges: List[GraphEdge] = []
        # Adjacency maps for O(1) traversal
        self._out_edges: Dict[str, List[GraphEdge]] = {}
        self._in_edges: Dict[str, List[GraphEdge]] = {}
        # Type indices
        self._nodes_by_type: Dict[str, Set[str]] = {
            "CASE": set(),
            "PARTY": set(),
            "ORGANIZATION": set(),
            "COURT": set(),
            "STATUTE": set(),
            "SECTION": set(),
            "PARAGRAPH": set(),
        }

    def add_node(self, node_id: str, node_type: str, name: str, attributes: Optional[Dict[str, Any]] = None) -> GraphNode:
        """Adds or updates a node in the graph."""
        if node_id in self.nodes:
            # Update attributes without overwriting
            if attributes:
                self.nodes[node_id].attributes.update(attributes)
            return self.nodes[node_id]

        node = GraphNode(
            id=node_id,
            node_type=node_type,
            name=name,
            attributes=attributes or {},
        )
        self.nodes[node_id] = node
        if node_type not in self._nodes_by_type:
            self._nodes_by_type[node_type] = set()
        self._nodes_by_type[node_type].add(node_id)
        self._out_edges[node_id] = []
        self._in_edges[node_id] = []
        return node

    def add_edge(
        self,
        source_id: str,
        target_id: str,
        edge_type: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Optional[GraphEdge]:
        """Adds a directed edge between two existing nodes."""
        if source_id not in self.nodes or target_id not in self.nodes:
            logger.warning(f"Cannot add edge {edge_type}: source '{source_id}' or target '{target_id}' missing.")
            return None

        # Check for existing duplicate edge
        edge_attrs = attributes or {}
        for existing in self._out_edges.get(source_id, []):
            if existing.target == target_id and existing.edge_type == edge_type:
                existing.attributes.update(edge_attrs)
                return existing

        edge = GraphEdge(
            source=source_id,
            target=target_id,
            edge_type=edge_type,
            attributes=edge_attrs,
        )
        self.edges.append(edge)
        self._out_edges[source_id].append(edge)
        self._in_edges[target_id].append(edge)
        return edge

    def add_case(
        self,
        document_key: str,
        case_title: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> GraphNode:
        """Registers a Supreme Court judgment node."""
        meta = metadata or {}
        node = self.add_node(
            node_id=f"case:{document_key}",
            node_type="CASE",
            name=case_title or document_key,
            attributes={
                "document_key": document_key,
                "case_title": case_title,
                "citation": meta.get("citation"),
                "case_id": meta.get("case_id"),
                "year": meta.get("judgment_year"),
                "court": meta.get("court", "Supreme Court of India"),
                "judge": meta.get("judge"),
                "disposal_nature": meta.get("disposal_nature"),
            },
        )

        # Automatically connect Court node
        court_name = meta.get("court", "Supreme Court of India")
        if court_name:
            court_node_id = f"court:{court_name.lower().replace(' ', '_')}"
            self.add_node(court_node_id, "COURT", court_name)
            self.add_edge(f"case:{document_key}", court_node_id, "DECIDED_BY_COURT")

        return node

    def add_party_or_organization(
        self,
        name: str,
        category: str,
        document_key: str,
        role: str = "INVOLVED_PARTY",
        confidence: float = 1.0,
    ) -> GraphNode:
        """Connects a party, organization, or litigant to a judgment."""
        clean_name = name.strip()
        node_type = "ORGANIZATION" if category.upper() == "ORGANIZATION" else "PARTY"
        node_id = f"{node_type.lower()}:{clean_name.lower().replace(' ', '_')}"

        node = self.add_node(
            node_id=node_id,
            node_type=node_type,
            name=clean_name,
            attributes={"category": category},
        )
        self.add_edge(
            source_id=f"case:{document_key}",
            target_id=node_id,
            edge_type="INVOLVES_PARTY",
            attributes={"role": role, "confidence": confidence},
        )
        return node

    def add_statute_and_section(
        self,
        statute_name: str,
        section_reference: Optional[str],
        document_key: str,
        paragraph_index: Optional[int] = None,
    ):
        """Registers and connects statute and section nodes to a judgment."""
        clean_stat = statute_name.strip()
        stat_id = f"statute:{clean_stat.lower().replace(' ', '_')}"
        self.add_node(stat_id, "STATUTE", clean_stat)
        self.add_edge(f"case:{document_key}", stat_id, "REFERENCES_STATUTE")

        if section_reference:
            clean_sec = section_reference.strip()
            sec_id = f"section:{clean_stat.lower().replace(' ', '_')}_{clean_sec.lower().replace(' ', '_')}"
            self.add_node(
                sec_id,
                "SECTION",
                clean_sec,
                attributes={"parent_statute": clean_stat},
            )
            self.add_edge(stat_id, sec_id, "CONTAINS_SECTION")
            self.add_edge(
                f"case:{document_key}",
                sec_id,
                "INVOKES_SECTION",
                attributes={"paragraph_index": paragraph_index},
            )

    def add_citation_relationship(
        self,
        source_document_key: str,
        target_document_key: str,
        citation_details: Dict[str, Any],
    ):
        """Builds directed CITES edge between two judgment nodes."""
        src_id = f"case:{source_document_key}"
        tgt_id = f"case:{target_document_key}"

        # Ensure target node exists
        if tgt_id not in self.nodes:
            self.add_node(
                node_id=tgt_id,
                node_type="CASE",
                name=citation_details.get("target_case_name") or target_document_key,
                attributes={
                    "document_key": target_document_key,
                    "case_title": citation_details.get("target_case_name"),
                    "year": citation_details.get("target_judgment_year"),
                },
            )

        self.add_edge(
            source_id=src_id,
            target_id=tgt_id,
            edge_type="CITES",
            attributes={
                "raw_text": citation_details.get("raw_text"),
                "normalized_text": citation_details.get("normalized_text"),
                "reporter_type": citation_details.get("subtype"),
                "paragraph_index": citation_details.get("paragraph_index"),
                "context_snippet": citation_details.get("context_snippet"),
                "resolution": citation_details.get("resolution_status", "RESOLVED"),
            },
        )

    def add_paragraph(
        self,
        document_key: str,
        paragraph_index: int,
        primary_role: str,
        confidence: float,
        text_snippet: str,
        char_start: int,
        char_end: int,
    ) -> GraphNode:
        """Connects a rhetorical paragraph node to its parent judgment."""
        para_id = f"para:{document_key}_p{paragraph_index}"
        node = self.add_node(
            node_id=para_id,
            node_type="PARAGRAPH",
            name=f"{document_key} [P{paragraph_index}] - {primary_role}",
            attributes={
                "document_key": document_key,
                "paragraph_index": paragraph_index,
                "primary_role": primary_role,
                "confidence": confidence,
                "text_snippet": text_snippet[:200],
                "char_start": char_start,
                "char_end": char_end,
                "verification_status": "UNVERIFIED_MODEL_PREDICTION",
            },
        )
        self.add_edge(
            source_id=f"case:{document_key}",
            target_id=para_id,
            edge_type="HAS_PARAGRAPH",
            attributes={"rhetorical_role": primary_role, "confidence": confidence},
        )
        return node

    # Traversal & Query Methods
    def get_case_subgraph(self, document_key: str) -> Dict[str, Any]:
        """Retrieves localized 1-hop knowledge neighborhood for a given judgment."""
        case_id = f"case:{document_key}"
        if case_id not in self.nodes:
            return {"case": None, "nodes": [], "edges": []}

        out_e = self._out_edges.get(case_id, [])
        in_e = self._in_edges.get(case_id, [])

        connected_node_ids = {case_id}
        for e in out_e:
            connected_node_ids.add(e.target)
        for e in in_e:
            connected_node_ids.add(e.source)

        sub_nodes = [asdict(self.nodes[nid]) for nid in connected_node_ids if nid in self.nodes]
        sub_edges = [asdict(e) for e in (out_e + in_e)]

        return {
            "document_key": document_key,
            "case_node": asdict(self.nodes[case_id]),
            "total_connected_nodes": len(sub_nodes),
            "total_connected_edges": len(sub_edges),
            "nodes": sub_nodes,
            "edges": sub_edges,
        }

    def get_citations_made_by(self, document_key: str) -> List[Dict[str, Any]]:
        """Finds all judgments cited by this judgment (forward citations)."""
        case_id = f"case:{document_key}"
        out_e = self._out_edges.get(case_id, [])
        return [
            {
                "target_case_key": self.nodes[e.target].attributes.get("document_key", e.target),
                "target_title": self.nodes[e.target].name,
                "edge_attributes": e.attributes,
            }
            for e in out_e if e.edge_type == "CITES"
        ]

    def get_citing_cases(self, document_key: str) -> List[Dict[str, Any]]:
        """Finds all judgments that cite this judgment (reverse citations / jurisprudence impact)."""
        case_id = f"case:{document_key}"
        in_e = self._in_edges.get(case_id, [])
        return [
            {
                "citing_case_key": self.nodes[e.source].attributes.get("document_key", e.source),
                "citing_title": self.nodes[e.source].name,
                "edge_attributes": e.attributes,
            }
            for e in in_e if e.edge_type == "CITES"
        ]

    def get_cases_referencing_statute(self, statute_canonical: str) -> List[str]:
        """Finds all judgment document keys that reference a given statute."""
        stat_id = f"statute:{statute_canonical.lower().replace(' ', '_')}"
        if stat_id not in self.nodes:
            return []
        in_e = self._in_edges.get(stat_id, [])
        return [
            self.nodes[e.source].attributes["document_key"]
            for e in in_e
            if e.edge_type == "REFERENCES_STATUTE" and "document_key" in self.nodes[e.source].attributes
        ]

    def to_dict(self) -> Dict[str, Any]:
        """Serializes entire graph to dictionary."""
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "nodes_by_type_summary": {k: len(v) for k, v in self._nodes_by_type.items()},
            "nodes": [asdict(n) for n in self.nodes.values()],
            "edges": [asdict(e) for e in self.edges],
        }

    def to_d3_network(self) -> Dict[str, Any]:
        """Exports graph to standard D3.js force-directed graph schema."""
        d3_nodes = [
            {"id": n.id, "label": n.name, "type": n.node_type, **n.attributes}
            for n in self.nodes.values()
        ]
        d3_links = [
            {"source": e.source, "target": e.target, "type": e.edge_type, **e.attributes}
            for e in self.edges
        ]
        return {"nodes": d3_nodes, "links": d3_links}

