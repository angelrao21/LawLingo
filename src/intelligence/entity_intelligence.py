"""
src/intelligence/entity_intelligence.py - Entity Intelligence Module for LawLingo.

Extracts, normalizes, and organizes legal entities across judgments and search candidates:
- PERSON, ORGANIZATION, COURT, STATUTE, SECTION, CASE_CITATION.
- Deterministic canonical normalization for statutes, courts, sections, and party titles.
- Strict preservation of document IDs, exact character offsets, and confidence scores.
- Avoids merging entities on uncertain similarity (strictly deterministic).
- Distinguishes model predictions from deterministic extractions.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Set, Tuple

logger = logging.getLogger("LawLingo.Intelligence.Entity")

# Canonical statute normalization lookup
CANONICAL_STATUTES = {
    # Indian Penal Code
    "ipc": "Indian Penal Code, 1860",
    "i.p.c": "Indian Penal Code, 1860",
    "i.p.c.": "Indian Penal Code, 1860",
    "indian penal code": "Indian Penal Code, 1860",
    "indian penal code 1860": "Indian Penal Code, 1860",
    "penal code": "Indian Penal Code, 1860",

    # Code of Criminal Procedure
    "crpc": "Code of Criminal Procedure, 1973",
    "cr.p.c": "Code of Criminal Procedure, 1973",
    "cr.p.c.": "Code of Criminal Procedure, 1973",
    "code of criminal procedure": "Code of Criminal Procedure, 1973",
    "code of criminal procedure 1973": "Code of Criminal Procedure, 1973",

    # Code of Civil Procedure
    "cpc": "Code of Civil Procedure, 1908",
    "c.p.c": "Code of Civil Procedure, 1908",
    "c.p.c.": "Code of Civil Procedure, 1908",
    "code of civil procedure": "Code of Civil Procedure, 1908",
    "code of civil procedure 1908": "Code of Civil Procedure, 1908",

    # Constitution
    "constitution": "Constitution of India",
    "constitution of india": "Constitution of India",
    "the constitution": "Constitution of India",

    # Evidence Act
    "evidence act": "Indian Evidence Act, 1872",
    "indian evidence act": "Indian Evidence Act, 1872",
    "indian evidence act 1872": "Indian Evidence Act, 1872",

    # Special / Commercial Acts
    "negotiable instruments act": "Negotiable Instruments Act, 1881",
    "negotiable instruments act 1881": "Negotiable Instruments Act, 1881",
    "ni act": "Negotiable Instruments Act, 1881",
    "n.i. act": "Negotiable Instruments Act, 1881",
    "arbitration and conciliation act": "Arbitration and Conciliation Act, 1996",
    "arbitration and conciliation act 1996": "Arbitration and Conciliation Act, 1996",
    "arbitration act": "Arbitration and Conciliation Act, 1996",
    "prevention of money laundering act": "Prevention of Money Laundering Act, 2002",
    "prevention of money laundering act 2002": "Prevention of Money Laundering Act, 2002",
    "pmla": "Prevention of Money Laundering Act, 2002",
    "ndps act": "Narcotic Drugs and Psychotropic Substances Act, 1985",
    "ndps": "Narcotic Drugs and Psychotropic Substances Act, 1985",
    "hindu marriage act": "Hindu Marriage Act, 1955",
    "hindu marriage act 1955": "Hindu Marriage Act, 1955",
    "hma": "Hindu Marriage Act, 1955",
    "motor vehicles act": "Motor Vehicles Act, 1988",
    "motor vehicles act 1988": "Motor Vehicles Act, 1988",
    "mv act": "Motor Vehicles Act, 1988",
    "m.v. act": "Motor Vehicles Act, 1988",
    "pocso act": "Protection of Children from Sexual Offences Act, 2012",
    "pocso": "Protection of Children from Sexual Offences Act, 2012",
    "consumer protection act": "Consumer Protection Act, 2019",
    "companies act": "Companies Act, 2013",
    "insolvency and bankruptcy code": "Insolvency and Bankruptcy Code, 2016",
    "ibc": "Insolvency and Bankruptcy Code, 2016",
    "specific relief act": "Specific Relief Act, 1963",
    "limitation act": "Limitation Act, 1963",
}

# Canonical court normalization lookup
CANONICAL_COURTS = {
    "supreme court of india": "Supreme Court of India",
    "supreme court": "Supreme Court of India",
    "apex court": "Supreme Court of India",
    "this court": "Supreme Court of India",
    "hon'ble supreme court": "Supreme Court of India",
    "hon'ble apex court": "Supreme Court of India",
    "court of session": "Court of Session",
    "sessions court": "Court of Session",
    "delhi high court": "High Court of Delhi",
    "high court of delhi": "High Court of Delhi",
    "bombay high court": "High Court of Bombay",
    "high court of bombay": "High Court of Bombay",
    "high court of judicature at bombay": "High Court of Bombay",
    "allahabad high court": "High Court of Judicature at Allahabad",
    "high court of judicature at allahabad": "High Court of Judicature at Allahabad",
    "madras high court": "High Court of Madras",
    "high court of madras": "High Court of Madras",
    "calcutta high court": "High Court of Calcutta",
    "high court of calcutta": "High Court of Calcutta",
    "karnataka high court": "High Court of Karnataka",
    "high court of karnataka": "High Court of Karnataka",
    "kerala high court": "High Court of Kerala",
    "high court of kerala": "High Court of Kerala",
    "punjab and haryana high court": "High Court of Punjab and Haryana",
    "high court of punjab and haryana": "High Court of Punjab and Haryana",
    "patna high court": "High Court of Judicature at Patna",
    "high court of judicature at patna": "High Court of Judicature at Patna",
    "telangana high court": "High Court for the State of Telangana",
    "high court of telangana": "High Court for the State of Telangana",
}

# Honorific person prefixes to strip for canonical representation
HONORIFIC_PREFIXES = [
    r"^(?:mr|mrs|ms|dr|prof|justice|shri|smt|adv|advocate|hon'ble|sh)\.?\s+",
]


def normalize_statute_name(raw_name: str) -> str:
    """Deterministically normalizes statute strings to canonical statutory names."""
    if not raw_name:
        return ""
    # Try spaced lowercase
    clean_spaced = re.sub(r"[\s\.,\-_/]+", " ", raw_name).strip().lower()
    if clean_spaced in CANONICAL_STATUTES:
        return CANONICAL_STATUTES[clean_spaced]

    # Try stripped lowercase (e.g. 'i.p.c.' -> 'ipc')
    clean_compact = re.sub(r"[\s\.,\-_/]+", "", raw_name).strip().lower()
    if clean_compact in CANONICAL_STATUTES:
        return CANONICAL_STATUTES[clean_compact]

    return raw_name.strip()


def normalize_court_name(raw_court: str) -> str:
    """Deterministically normalizes court strings to standard institutional court names."""
    if not raw_court:
        return ""
    clean = re.sub(r"[\s\.,\-_/]+", " ", raw_court).strip().lower()
    # Strip honorific prefix
    clean_core = re.sub(r"^(?:hon'ble|the)\s+", "", clean).strip()

    return (
        CANONICAL_COURTS.get(clean)
        or CANONICAL_COURTS.get(clean_core)
        or raw_court.strip()
    )


def normalize_section_reference(raw_sec: str) -> str:
    """
    Normalizes Section / Article references:
    - 'u/s 482', 'Sec. 482', 's. 482', 'Section 482' -> 'Section 482'
    - 'Art. 21', 'Article 21' -> 'Article 21'
    - 'Section 498-A', 'Sec. 498A' -> 'Section 498A'
    """
    if not raw_sec:
        return ""
    s = raw_sec.strip()

    # Article matching
    m_art = re.search(r"\b(?:art\.?|article)\s*(\d+[a-z]*)\b", s, re.IGNORECASE)
    if m_art:
        return f"Article {m_art.group(1).upper()}"

    # Section matching
    m_sec = re.search(r"\b(?:u/s|sec\.?|section|s\.?)\s*(\d+)(?:[-_]?([a-z]+))?\b", s, re.IGNORECASE)
    if m_sec:
        base_num = m_sec.group(1)
        sub_letter = m_sec.group(2).upper() if m_sec.group(2) else ""
        return f"Section {base_num}{sub_letter}"

    # Pure number fallback if preceded by section keyword
    m_num = re.search(r"\b(\d+[a-z]?)\b", s, re.IGNORECASE)
    if m_num:
        return f"Section {m_num.group(1).upper()}"

    return s


def clean_person_name(raw_person: str) -> str:
    """
    Strips professional / judicial honorifics while strictly preserving
    the exact individual name without fuzzy merging.
    """
    if not raw_person:
        return ""
    name = raw_person.strip()
    for pattern in HONORIFIC_PREFIXES:
        name = re.sub(pattern, "", name, flags=re.IGNORECASE).strip()
    # Strip trailing judicial designators (e.g., 'JJ.', 'J.')
    name = re.sub(r",?\s*(?:jj?\.?|cj?\.?)$", "", name, flags=re.IGNORECASE).strip()
    return name


class EntityIntelligenceModule:
    """
    Production Entity Intelligence Module for LawLingo.
    Organizes legal entities extracted from judgments and search candidates into
    a verified, normalized entity directory with strict provenance and offset tracking.
    """

    def __init__(self, ner_service=None, citation_extractor=None):
        self.ner_service = ner_service
        self.citation_extractor = citation_extractor

    def process_entities(
        self,
        raw_entities: List[Dict[str, Any]],
        document_key: str,
        document_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Organizes, normalizes, and indexes extracted entities for a document.

        Parameters:
            raw_entities: List of raw entity dictionaries from NER or citation extractor.
            document_key: Canonical document identifier (e.g. '2023_INSC_1008').
            document_text: Optional full text of the document for contextual resolution.

        Returns:
            Dict containing normalized entities categorized by type with provenance.
        """
        organized: Dict[str, List[Dict[str, Any]]] = {
            "PERSON": [],
            "ORGANIZATION": [],
            "COURT": [],
            "STATUTE": [],
            "SECTION": [],
            "CASE_CITATION": [],
            "OTHER": [],
        }

        # Track seen exact spans to prevent duplicate recording
        seen_spans: Set[Tuple[int, int, str]] = set()

        for ent in raw_entities:
            label = str(ent.get("label", "")).upper().strip()
            text = str(ent.get("text", "")).strip()
            if not text:
                continue

            # Filter out single-character noise or common English stopwords misclassified as entities
            if len(text) < 2 or text.lower() in ("the", "and", "of", "in", "to", "for", "with", "at", "by", "from", "on", "a", "an", "is", "was", "are", "were", "it", "as", "be", "or"):
                continue

            confidence = float(ent.get("confidence", 1.0))
            source = ent.get("source", "neural_ner")

            # Neural NER entities must satisfy minimum confidence threshold
            if source == "neural_ner" and confidence < 0.25:
                continue

            start_char = ent.get("start_char", ent.get("start", 0))
            end_char = ent.get("end_char", ent.get("end", start_char + len(text)))
            para_idx = ent.get("paragraph_index")

            span_key = (start_char, end_char, label)
            if span_key in seen_spans:
                continue
            seen_spans.add(span_key)

            # Normalization per category
            normalized_text = text
            metadata = ent.get("metadata", {}).copy()

            if label == "STATUTE":
                normalized_text = normalize_statute_name(text)
                metadata["statute_canonical"] = normalized_text
            elif label == "COURT":
                normalized_text = normalize_court_name(text)
                metadata["court_canonical"] = normalized_text
            elif label == "SECTION":
                normalized_text = normalize_section_reference(text)
                metadata["section_canonical"] = normalized_text
            elif label == "PERSON":
                cleaned = clean_person_name(text)
                if cleaned:
                    normalized_text = cleaned
            elif label == "CASE_CITATION":
                normalized_text = ent.get("normalized_text", text)

            entry = {
                "entity_id": f"{document_key}_{start_char}_{end_char}_{label}",
                "document_key": document_key,
                "label": label,
                "raw_text": text,
                "normalized_text": normalized_text,
                "start_char": start_char,
                "end_char": end_char,
                "paragraph_index": para_idx,
                "confidence": round(confidence, 4),
                "source": source,
                "verification_status": "DETERMINISTIC" if source == "citation_extractor" else "MODEL_PREDICTION_UNVERIFIED",
                "metadata": metadata,
            }

            if label in organized:
                organized[label].append(entry)
            else:
                organized["OTHER"].append(entry)

        # Build distinct entity catalog (unique normalized entities per category)
        unique_catalog = {}
        for category, items in organized.items():
            unique_catalog[category] = list({item["normalized_text"] for item in items if item["normalized_text"]})

        return {
            "document_key": document_key,
            "total_entities_count": sum(len(v) for v in organized.values()),
            "entities_by_category": organized,
            "unique_entities_summary": unique_catalog,
        }

    def link_sections_to_statutes(
        self,
        sections: List[Dict[str, Any]],
        statutes: List[Dict[str, Any]],
        document_text: str,
        proximity_window: int = 120,
    ) -> List[Dict[str, Any]]:
        """
        Deterministically associates statutory sections with their governing statute
        when they occur in close lexical proximity (e.g. 'Section 482 of CrPC').
        Avoids speculative linkage.
        """
        linked_sections = []
        for sec in sections:
            s_start = sec.get("start_char", 0)
            s_end = sec.get("end_char", s_start)

            parent_statute = None
            min_dist = float("inf")

            # Check for immediate textual pattern 'of the <Statute>'
            snippet = document_text[s_start : s_end + proximity_window] if document_text else ""
            for stat in statutes:
                stat_name = stat.get("raw_text", "").strip()
                if not stat_name or len(stat_name) < 2:
                    continue
                # Require word-boundary match to avoid matching 'Act' in 'Action'
                pattern = r"\b" + re.escape(stat_name) + r"\b"
                m = re.search(pattern, snippet, re.IGNORECASE)
                if m:
                    dist = m.start()
                    if dist < min_dist:
                        min_dist = dist
                        parent_statute = stat.get("normalized_text")

            # If not found after, check before
            if not parent_statute and document_text:
                pre_snippet = document_text[max(0, s_start - proximity_window) : s_start]
                for stat in statutes:
                    stat_name = stat.get("raw_text", "").strip()
                    if not stat_name or len(stat_name) < 2:
                        continue
                    pattern = r"\b" + re.escape(stat_name) + r"\b"
                    matches = list(re.finditer(pattern, pre_snippet, re.IGNORECASE))
                    if matches:
                        last_m = matches[-1]
                        dist = len(pre_snippet) - last_m.end()
                        if dist < min_dist:
                            min_dist = dist
                            parent_statute = stat.get("normalized_text")

            sec_copy = sec.copy()
            sec_copy["parent_statute"] = parent_statute
            sec_copy["statute_linkage"] = "DETERMINISTIC_PROXIMITY" if parent_statute else "UNLINKED"

            # Doctrinal validation: Constitution has Articles, Codes/Acts have Sections
            norm_sec = sec_copy.get("normalized_text", "")
            if parent_statute == "Constitution of India":
                if norm_sec.startswith("Section "):
                    norm_sec = "Article " + norm_sec[len("Section "):]
                    sec_copy["normalized_text"] = norm_sec
            elif parent_statute in (
                "Code of Criminal Procedure, 1973",
                "Indian Penal Code, 1860",
                "Code of Civil Procedure, 1908",
                "Indian Evidence Act, 1872",
            ):
                if norm_sec.startswith("Article "):
                    norm_sec = "Section " + norm_sec[len("Article "):]
                    sec_copy["normalized_text"] = norm_sec

            # Validate offset against actual document text
            if document_text and 0 <= s_start < len(document_text) and s_start < s_end <= len(document_text):
                actual_slice = document_text[s_start:s_end].strip()
                raw_ref = sec.get("raw_text", "").strip()
                sec_copy["text_offset_verified"] = (actual_slice == raw_ref)
            else:
                sec_copy["text_offset_verified"] = False

            linked_sections.append(sec_copy)

        return linked_sections
