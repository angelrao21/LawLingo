"""
temporal_and_enrichment.py - Shared Temporal Filtering & Legal Judgment Enrichment.

Provides:
1. Temporal filtering (preventing future-case retrieval when a query case date is supplied).
2. Deterministic legal signal extraction (statutes, sections, citations, legal issues) without any LLM.
3. Result enrichment returning top-K unique judgments with relevance scores, matched legal issues,
   statutes, supporting passages (with page references), and verified citations.
"""

import datetime
import re
from typing import Any, Dict, List, Optional, Set

from src.citation.extractor import LegalCitationExtractor

# Compiled regex patterns for Indian statutory provisions and acts
SECTION_PATTERN = re.compile(
    r"\b(?:Section|Sec\.?|S\.?|u/s|Article|Art\.?|Order|Rule)\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\([a-z]\))?",
    re.IGNORECASE,
)

STATUTE_PATTERN = re.compile(
    r"\b(?:"
    r"Indian Penal Code|IPC|Code of Criminal Procedure|Cr\.?P\.?C\.?|Code of Civil Procedure|C\.?P\.?C\.?|"
    r"Indian Evidence Act|Evidence Act|Constitution of India|Negotiable Instruments Act|NI Act|"
    r"NDPS Act|Narcotic Drugs and Psychotropic Substances Act|Arbitration and Conciliation Act|"
    r"Insolvency and Bankruptcy Code|IBC|PMLA|Prevention of Money Laundering Act|"
    r"Hindu Marriage Act|Motor Vehicles Act|Consumer Protection Act|POCSO|Specific Relief Act|"
    r"Transfer of Property Act|Indian Contract Act|Companies Act|Income Tax Act|SARFAESI Act|"
    r"Prevention of Corruption Act|Limitation Act|Contempt of Courts Act|BNS|BNSS|BSA"
    r")\b",
    re.IGNORECASE,
)

_CITATION_EXTRACTOR = LegalCitationExtractor()


def parse_legal_date(date_val: Any, year_val: Any = None) -> Optional[datetime.date]:
    """
    Parse decision_date (DD-MM-YYYY, YYYY-MM-DD, DD/MM/YYYY) or fallback to judgment_year.
    """
    if date_val and isinstance(date_val, str):
        clean = date_val.strip()
        for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%Y/%m/%d"):
            try:
                return datetime.datetime.strptime(clean, fmt).date()
            except ValueError:
                continue
        # Try extracting 4-digit year from string
        m = re.search(r"\b(19\d{2}|20\d{2})\b", clean)
        if m:
            return datetime.date(int(m.group(1)), 1, 1)

    if year_val is not None:
        try:
            y = int(year_val)
            if 1800 <= y <= 2100:
                return datetime.date(y, 1, 1)
        except (ValueError, TypeError):
            pass

    return None


def is_prior_or_same_date(
    candidate_date_str: Any,
    candidate_year: Any,
    query_max_date: Optional[datetime.date],
) -> bool:
    """
    Returns True if candidate judgment is on or before query_max_date (prevents future-case retrieval).
    """
    if query_max_date is None:
        return True
    cand_date = parse_legal_date(candidate_date_str, candidate_year)
    if cand_date is None:
        return True
    return cand_date <= query_max_date


def extract_statutes_and_sections(text: str) -> Dict[str, Set[str]]:
    """
    Deterministically extract normalized statutory sections/articles and act names from legal text.
    """
    if not text:
        return {"sections": set(), "statutes": set()}

    sections = set()
    for m in SECTION_PATTERN.findall(text):
        norm = re.sub(r"\s+", " ", m.strip().lower())
        norm = norm.replace("sec.", "section").replace("s.", "section").replace("art.", "article")
        sections.add(norm)

    statutes = set()
    for m in STATUTE_PATTERN.findall(text):
        statutes.add(re.sub(r"\s+", " ", m.strip().upper()))

    return {"sections": sections, "statutes": statutes}


def extract_verified_citations(text: str, candidate_citation: Optional[str] = None) -> List[str]:
    """
    Extract verified legal citations from passage text and candidate metadata.
    """
    found: List[str] = []
    seen: Set[str] = set()

    if candidate_citation and isinstance(candidate_citation, str) and candidate_citation.strip():
        c = candidate_citation.strip()
        found.append(c)
        seen.add(c.lower())

    if text:
        try:
            extracted = _CITATION_EXTRACTOR.extract_citations(text)
            for item in extracted:
                raw = getattr(item, "normalized_text", None) or getattr(item, "raw_text", None) or str(item)
                raw = raw.strip()
                if raw and raw.lower() not in seen:
                    found.append(raw)
                    seen.add(raw.lower())
        except Exception:
            pass

    return found[:10]


def extract_legal_issues_from_text(text: str, max_issues: int = 3) -> List[str]:
    """
    Deterministically extract issue-bearing sentences using legal cue phrases without any LLM.
    """
    if not text:
        return []
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    issue_cues = (
        "whether", "question", "issue", "maintainab", "jurisdiction",
        "quash", "bail", "appeal", "validity", "constitution", "section ", "article ",
    )
    issues = []
    for s in sentences:
        s_low = s.lower()
        if any(cue in s_low for cue in issue_cues) and 25 <= len(s) <= 320:
            issues.append(s)
            if len(issues) >= max_issues:
                break
    if not issues and sentences:
        issues = [s[:240] for s in sentences[:1] if len(s) > 20]
    return issues


def format_enriched_judgment(
    base_result: Dict[str, Any],
    query_signals: Dict[str, Set[str]],
    score: float,
    score_breakdown: Optional[Dict[str, Any]] = None,
    rhetorical_role: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Enrich a unique judgment result with matched statutes, legal issues, supporting passages,
    and verified citations.
    """
    snippet = base_result.get("snippet") or base_result.get("chunk_text") or ""
    cand_signals = extract_statutes_and_sections(snippet)

    matched_sections = sorted(list(query_signals.get("sections", set()) & cand_signals["sections"]))
    matched_statutes = sorted(list(query_signals.get("statutes", set()) & cand_signals["statutes"]))
    all_statutes = sorted(list(cand_signals["statutes"] | cand_signals["sections"]))[:8]

    verified_cits = extract_verified_citations(snippet, base_result.get("citation"))
    issues = extract_legal_issues_from_text(snippet)

    enriched = dict(base_result)
    enriched["score"] = round(float(score), 6)
    if score_breakdown:
        enriched["score_breakdown"] = score_breakdown
    if rhetorical_role:
        enriched["rhetorical_role"] = rhetorical_role

    enriched["matched_statutes"] = matched_statutes or all_statutes[:5]
    enriched["matched_sections"] = matched_sections
    enriched["matched_legal_issues"] = issues
    enriched["verified_citations"] = verified_cits
    enriched["supporting_passages"] = [
        {
            "chunk_id": base_result.get("chunk_id"),
            "page_start": base_result.get("page_start"),
            "page_end": base_result.get("page_end"),
            "rhetorical_role": rhetorical_role or "UNKNOWN",
            "excerpt": snippet,
        }
    ]
    return enriched
