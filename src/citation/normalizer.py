"""
LawLingo Legal Citation Normalizer.

Standardizes extracted legal citations, statutes, and statutory provisions into
consistent canonical representations.
"""

import re
from typing import Dict, Any, Tuple, Optional
from src.citation.patterns import STATUTE_ABBREVIATIONS


def int_to_roman(num: int) -> str:
    """Converts an integer to Roman numerals (e.g. 7 -> VII, 39 -> XXXIX)."""
    val = [
        1000, 900, 500, 400,
        100, 90, 50, 40,
        10, 9, 5, 4,
        1
    ]
    syb = [
        "M", "CM", "D", "CD",
        "C", "XC", "L", "XL",
        "X", "IX", "V", "IV",
        "I"
    ]
    roman_num = ""
    i = 0
    while num > 0:
        for _ in range(num // val[i]):
            roman_num += syb[i]
            num -= val[i]
        i += 1
    return roman_num


def normalize_roman_order(order_str: str) -> str:
    """Ensures Order designation is standardized Roman numeral (e.g. '7' -> 'VII')."""
    order_clean = order_str.strip().upper()
    if order_clean.isdigit():
        return int_to_roman(int(order_clean))
    return order_clean


def normalize_neutral_citation(year: int, number: int) -> Tuple[str, Dict[str, Any]]:
    """Normalizes Supreme Court Neutral Citation (e.g. 2023 INSC 1004)."""
    canonical = f"{year} INSC {number}"
    meta = {
        "year": year,
        "journal": "INSC",
        "number": number,
        "document_key_candidate": f"{year}_INSC_{number}"
    }
    return canonical, meta


def normalize_scr_citation(year: int, volume: int, page: int) -> Tuple[str, Dict[str, Any]]:
    """
    Normalizes Supreme Court Reports Citation.
    Formatted to match source_lookup.parquet citation column: '[YYYY] VOL S.C.R. PAGE'
    """
    canonical = f"[{year}] {volume} S.C.R. {page}"
    meta = {
        "year": year,
        "volume": volume,
        "journal": "S.C.R.",
        "page": page,
        "alt_canonical": f"[{year}] {volume} SCR {page}"
    }
    return canonical, meta


def normalize_scc_citation(year: int, volume: int, page: int) -> Tuple[str, Dict[str, Any]]:
    """Normalizes Supreme Court Cases Citation (e.g. (2014) 15 SCC 578)."""
    canonical = f"({year}) {volume} SCC {page}"
    meta = {
        "year": year,
        "volume": volume,
        "journal": "SCC",
        "page": page
    }
    return canonical, meta


def normalize_scc_online_citation(year: int, court: str, number: int) -> Tuple[str, Dict[str, Any]]:
    """Normalizes SCC OnLine Citation (e.g. 2023 SCC OnLine SC 255)."""
    clean_court = "SC" if court.upper() in ["SC", "SUPREME COURT"] else court.upper()
    canonical = f"{year} SCC OnLine {clean_court} {number}"
    meta = {
        "year": year,
        "journal": "SCC OnLine",
        "court": clean_court,
        "number": number
    }
    return canonical, meta


def normalize_air_citation(year: int, court: str, page: int) -> Tuple[str, Dict[str, Any]]:
    """Normalizes All India Reporter Citation (e.g. AIR 1967 SC 1643)."""
    clean_court = "SC" if court.upper().replace(".", "").replace(" ", "") in ["SC", "SUPREMECOURT"] else court.upper()
    canonical = f"AIR {year} {clean_court} {page}"
    meta = {
        "year": year,
        "journal": "AIR",
        "court": clean_court,
        "page": page
    }
    return canonical, meta


def normalize_statute_name(raw_name: str, year: Optional[int] = None) -> Tuple[str, Dict[str, Any]]:
    """
    Normalizes a statute name, expanding abbreviations and standardizing title cases.
    """
    cleaned = raw_name.strip()
    # Strip leading 'the ' or 'The '
    cleaned = re.sub(r"^(?:the|The)\s+", "", cleaned)
    # Remove redundant whitespace
    cleaned = re.sub(r"\s+", " ", cleaned)

    lookup_key = re.sub(r"[\s\.]+", "", cleaned.upper())
    for abbr_k, full_act in STATUTE_ABBREVIATIONS.items():
        clean_abbr = re.sub(r"[\s\.]+", "", abbr_k.upper())
        if lookup_key == clean_abbr:
            # Found standard abbreviation
            act_year_match = re.search(r",\s*(\d{4})$", full_act)
            act_year = int(act_year_match.group(1)) if act_year_match else year
            return full_act, {
                "act_name": full_act.split(",")[0],
                "year": act_year,
                "is_abbreviation_expansion": True,
                "original_abbr": raw_name.strip()
            }

    if year:
        # Check if year is already part of the name
        if not re.search(rf",\s*{year}$", cleaned):
            canonical = f"{cleaned}, {year}"
        else:
            canonical = cleaned
        meta = {"act_name": cleaned.split(",")[0], "year": year, "is_abbreviation_expansion": False}
    else:
        canonical = cleaned
        meta = {"act_name": cleaned, "year": None, "is_abbreviation_expansion": False}

    return canonical, meta


def normalize_section_reference(prefix: str, number: str) -> Tuple[str, Dict[str, Any]]:
    """
    Normalizes statutory sections, sub-sections, and articles into canonical form.
    E.g. 'u/s. 13(2)' -> 'Section 13(2)', 'Art. 21' -> 'Article 21'.
    """
    clean_num = re.sub(r"\s+", " ", number.strip())
    p_lower = prefix.lower().replace(".", "").replace(" ", "")

    if "art" in p_lower:
        is_plural = any(sep in clean_num for sep in [",", "and", "to"])
        prov_type = "Articles" if is_plural else "Article"
        canonical = f"{prov_type} {clean_num}"
    else:
        is_plural = ("ss" in p_lower) or any(sep in clean_num for sep in [",", "and", "to"])
        prov_type = "Sections" if is_plural else "Section"
        canonical = f"{prov_type} {clean_num}"

    meta = {
        "provision_type": prov_type,
        "number": clean_num,
        "is_multiple": is_plural
    }
    return canonical, meta


def normalize_order_rule_reference(order: str, rule: str) -> Tuple[str, Dict[str, Any]]:
    """Normalizes procedural Order and Rule references (e.g. 'Order VII Rule 11')."""
    norm_order = normalize_roman_order(order)
    clean_rule = re.sub(r"\s+", " ", rule.strip())
    is_plural_rule = any(sep in clean_rule for sep in [",", "and", "to"])
    rule_label = "Rules" if is_plural_rule else "Rule"

    canonical = f"Order {norm_order} {rule_label} {clean_rule}"
    meta = {
        "provision_type": "Order_Rule",
        "order": norm_order,
        "rule": clean_rule,
        "is_multiple": is_plural_rule
    }
    return canonical, meta

