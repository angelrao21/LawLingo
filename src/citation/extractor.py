"""
LawLingo Legal Citation Extractor.

Deterministic extraction of Indian Supreme Court case citations, neutral citations,
reporters (SCR, SCC, AIR), statutes, acts, and statutory provisions.
Handles formatting variations, character offset tracking, normalization, and corpus matching.
"""

import re
from typing import List, Dict, Any, Optional

from src.citation.models import (
    ExtractedCitation,
    CitationType,
    CaseCitationSubtype,
)
from src.citation.patterns import (
    NEUTRAL_CITATION_PATTERN,
    SCR_CITATION_PATTERN,
    SCC_CITATION_PATTERN,
    SCC_ONLINE_PATTERN,
    AIR_CITATION_PATTERN,
    OTHER_REPORTER_PATTERN,
    FULL_STATUTE_PATTERN,
    CONSTITUTION_PATTERN,
    STATUTE_ABBR_PATTERN,
    SECTION_PATTERN,
    ARTICLE_PATTERN,
    ORDER_RULE_PATTERN,
    STANDALONE_RULE_PATTERN,
)
from src.citation.normalizer import (
    normalize_neutral_citation,
    normalize_scr_citation,
    normalize_scc_citation,
    normalize_scc_online_citation,
    normalize_air_citation,
    normalize_statute_name,
    normalize_section_reference,
    normalize_order_rule_reference,
)
from src.citation.matcher import CitationMatcher


class LegalCitationExtractor:
    def __init__(self, matcher: Optional[CitationMatcher] = None, auto_load_matcher: bool = True):
        if matcher is not None:
            self.matcher = matcher
        elif auto_load_matcher:
            try:
                self.matcher = CitationMatcher()
            except Exception:
                self.matcher = None
        else:
            self.matcher = None

    def extract(self, text: str) -> List[ExtractedCitation]:
        """
        Extracts all legal citations, statutes, and statutory provisions from text.
        Returns a sorted, non-overlapping list of ExtractedCitation objects with exact offsets.
        """
        if not text:
            return []

        candidates: List[ExtractedCitation] = []

        # ----------------------------------------------------
        # 1. CASE CITATIONS
        # ----------------------------------------------------

        # Neutral Citations (INSC)
        for m in NEUTRAL_CITATION_PATTERN.finditer(text):
            raw = m.group(0)
            year = int(m.group("year"))
            number = int(m.group("number"))
            norm, meta = normalize_neutral_citation(year, number)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.CASE_CITATION.value,
                subtype=CaseCitationSubtype.NEUTRAL.value,
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # Supreme Court Reports (SCR)
        for m in SCR_CITATION_PATTERN.finditer(text):
            raw = m.group(0)
            year = int(m.group("year"))
            volume = int(m.group("volume"))
            page = int(m.group("page"))
            norm, meta = normalize_scr_citation(year, volume, page)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.CASE_CITATION.value,
                subtype=CaseCitationSubtype.SCR.value,
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # Supreme Court Cases (SCC)
        for m in SCC_CITATION_PATTERN.finditer(text):
            raw = m.group(0)
            year = int(m.group("year1") or m.group("year2") or m.group("year3"))
            volume = int(m.group("volume1") or m.group("volume2") or m.group("volume3"))
            page = int(m.group("page"))
            norm, meta = normalize_scc_citation(year, volume, page)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.CASE_CITATION.value,
                subtype=CaseCitationSubtype.SCC.value,
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # SCC OnLine
        for m in SCC_ONLINE_PATTERN.finditer(text):
            raw = m.group(0)
            year = int(m.group("year"))
            court = m.group("court")
            number = int(m.group("number"))
            norm, meta = normalize_scc_online_citation(year, court, number)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.CASE_CITATION.value,
                subtype=CaseCitationSubtype.SCC_ONLINE.value,
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # All India Reporter (AIR)
        for m in AIR_CITATION_PATTERN.finditer(text):
            raw = m.group(0)
            year = int(m.group("year"))
            court = m.group("court")
            page = int(m.group("page"))
            norm, meta = normalize_air_citation(year, court, page)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.CASE_CITATION.value,
                subtype=CaseCitationSubtype.AIR.value,
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # Other Reporters (GLR, MLJ, DLT, etc.)
        for m in OTHER_REPORTER_PATTERN.finditer(text):
            raw = m.group(0)
            year = int(m.group("year"))
            volume = int(m.group("volume") or m.group("volume2") or 1)
            journal = m.group("journal").upper()
            page = int(m.group("page"))
            norm = f"({year}) {volume} {journal} {page}"
            candidates.append(ExtractedCitation(
                citation_type=CitationType.CASE_CITATION.value,
                subtype=CaseCitationSubtype.OTHER_REPORTER.value,
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata={"year": year, "volume": volume, "journal": journal, "page": page},
            ))

        # ----------------------------------------------------
        # 2. STATUTES AND ACTS
        # ----------------------------------------------------

        # Full Acts: e.g. "Prevention of Corruption Act, 1988"
        for m in FULL_STATUTE_PATTERN.finditer(text):
            raw = m.group(0)
            start = m.start()
            end = m.end()
            # Clean leading prepositions/articles
            prep_m = re.match(r"^(?:(?:under|in|pursuant to|as per|by|with)\s+)?(?:(?:the|The)\s+)?", raw, re.I)
            if prep_m and prep_m.end() > 0 and prep_m.end() < len(raw):
                cut = prep_m.end()
                raw = raw[cut:]
                start += cut

            act_name = m.group("act_name")
            year = int(m.group("year"))
            norm, meta = normalize_statute_name(act_name, year)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.STATUTE.value,
                subtype="FULL_ACT",
                raw_text=raw,
                start=start,
                end=end,
                normalized=norm,
                metadata=meta,
            ))

        # Constitution of India
        for m in CONSTITUTION_PATTERN.finditer(text):
            raw = m.group(0)
            start = m.start()
            end = m.end()
            prep_m = re.match(r"^(?:(?:under|in|pursuant to|as per|by|with)\s+)?(?:(?:the|The)\s+)?", raw, re.I)
            if prep_m and prep_m.end() > 0 and prep_m.end() < len(raw):
                cut = prep_m.end()
                raw = raw[cut:]
                start += cut

            norm = "Constitution of India"
            candidates.append(ExtractedCitation(
                citation_type=CitationType.STATUTE.value,
                subtype="CONSTITUTION",
                raw_text=raw,
                start=start,
                end=end,
                normalized=norm,
                metadata={"act_name": norm, "year": 1950, "is_constitution": True},
            ))

        # Common Statute Abbreviations (IPC, CrPC, CPC, PMLA, etc.)
        for m in STATUTE_ABBR_PATTERN.finditer(text):
            raw = m.group(0)
            norm, meta = normalize_statute_name(raw)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.STATUTE.value,
                subtype="ACT_ABBREVIATION",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # ----------------------------------------------------
        # 3. STATUTORY SECTIONS, ARTICLES, AND ORDERS
        # ----------------------------------------------------

        # Orders and Rules: e.g. "Order VII Rule 11"
        for m in ORDER_RULE_PATTERN.finditer(text):
            raw = m.group(0)
            order = m.group("order")
            rule = m.group("rule")
            norm, meta = normalize_order_rule_reference(order, rule)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.SECTION.value,
                subtype="ORDER_RULE",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # Constitutional Articles: e.g. "Article 21", "Art. 39A"
        for m in ARTICLE_PATTERN.finditer(text):
            raw = m.group(0)
            prefix = m.group("prefix")
            number = m.group("number")
            norm, meta = normalize_section_reference(prefix, number)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.SECTION.value,
                subtype="ARTICLE",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # Statutory Sections: e.g. "Section 302", "u/s. 13(2)"
        for m in SECTION_PATTERN.finditer(text):
            raw = m.group(0)
            prefix = m.group("prefix")
            number = m.group("number")
            norm, meta = normalize_section_reference(prefix, number)
            candidates.append(ExtractedCitation(
                citation_type=CitationType.SECTION.value,
                subtype="SECTION",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata=meta,
            ))

        # Standalone Rules: e.g. "Rule 9(2)"
        for m in STANDALONE_RULE_PATTERN.finditer(text):
            raw = m.group(0)
            number = m.group("number")
            norm = f"Rule {number.strip()}"
            candidates.append(ExtractedCitation(
                citation_type=CitationType.SECTION.value,
                subtype="RULE",
                raw_text=raw,
                start=m.start(),
                end=m.end(),
                normalized=norm,
                metadata={"provision_type": "Rule", "number": number.strip()},
            ))

        # ----------------------------------------------------
        # 4. OVERLAP RESOLUTION & SPAN DEDUPLICATION
        # ----------------------------------------------------
        resolved = self._resolve_overlapping_citations(candidates, text)

        # ----------------------------------------------------
        # 5. CONTEXT LINKING (SECTION -> STATUTE)
        # ----------------------------------------------------
        self._link_sections_to_parent_statutes(resolved, text)

        # ----------------------------------------------------
        # 6. CORPUS MATCHING (IF MATCHER ATTACHED)
        # ----------------------------------------------------
        if self.matcher:
            for cit in resolved:
                if cit.citation_type == CitationType.CASE_CITATION.value:
                    self.matcher.match(cit)

        return resolved

    def _resolve_overlapping_citations(
        self, candidates: List[ExtractedCitation], text: str
    ) -> List[ExtractedCitation]:
        """
        Sorts candidate spans and drops overlapping spans, keeping the longer, more informative span.
        Validates text[start:end] == raw_text.
        """
        if not candidates:
            return []

        # Validate offsets
        valid = []
        for c in candidates:
            if text[c.start:c.end] == c.raw_text:
                valid.append(c)

        # Sort primarily by start offset ascending, then by span length descending
        valid.sort(key=lambda c: (c.start, -(c.end - c.start)))

        resolved: List[ExtractedCitation] = []
        last_end = -1

        for c in valid:
            if c.start >= last_end:
                resolved.append(c)
                last_end = c.end
            else:
                # Overlap detected: since sorted by length descending for same start, keep existing
                continue

        return resolved

    def _link_sections_to_parent_statutes(self, citations: List[ExtractedCitation], text: str):
        """
        Detects prepositional associations linking sections/articles to governing statutes.
        E.g. "Section 302 of the IPC" -> Section 302 linked to parent "Indian Penal Code, 1860".
        """
        statutes = [c for c in citations if c.citation_type == CitationType.STATUTE.value]
        sections = [c for c in citations if c.citation_type == CitationType.SECTION.value]

        for sec in sections:
            # Look for subsequent statute within 25 characters
            for stat in statutes:
                if stat.start > sec.end and (stat.start - sec.end) <= 25:
                    intervening = text[sec.end:stat.start].strip().lower()
                    if intervening in ["of", "of the", "r/w", "read with", "under", "under the", "in"]:
                        sec.metadata["parent_statute"] = stat.normalized
                        sec.metadata["parent_statute_span"] = [stat.start, stat.end]
                        break
