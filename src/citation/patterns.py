"""
LawLingo Legal Citation Regular Expressions.

Pre-compiled, deterministic regular expressions for extracting:
- Supreme Court Neutral Citations (INSC)
- Supreme Court Reports (SCR)
- Supreme Court Cases (SCC, SCC OnLine)
- All India Reporter (AIR)
- Statutes, Acts, Codes, and Abbreviations
- Statutory Sections, Articles, Orders, and Rules
"""

import re

# 1. CASE CITATIONS

# Neutral Citation: e.g. "2023 INSC 1004", "[2024] INSC 416", "2023 INSC 12"
NEUTRAL_CITATION_PATTERN = re.compile(
    r"(?:\[?(?P<year>20\d\d)\]?\s*I\.?N\.?S\.?C\.?\s*(?P<number>\d{1,5})\b)",
    re.IGNORECASE,
)

# Supreme Court Reports (SCR): e.g. "[2023] 16 S.C.R. 644", "(2023) 14 SCR 813", "[2024] 2 S.C.R. 110"
SCR_CITATION_PATTERN = re.compile(
    r"(?:[\[\(]?(?P<year>19\d\d|20\d\d)[\]\)]?\s+(?P<volume>\d{1,3})\s+(?P<journal>S\.?\s*C\.?\s*R\.?|SCR)\s+(?P<page>\d{1,5})\b)",
    re.IGNORECASE,
)

# Supreme Court Cases (SCC): e.g. "(2014) 15 SCC 578", "2021 (2) SCC 1", "(2005) 3 S.C.C. 241"
SCC_CITATION_PATTERN = re.compile(
    r"(?:(?:\((?P<year1>19\d\d|20\d\d)\)\s*(?P<volume1>\d{1,3})|(?P<year2>19\d\d|20\d\d)\s*\((?P<volume2>\d{1,3})\)|\[(?P<year3>19\d\d|20\d\d)\]\s*(?P<volume3>\d{1,3}))\s+(?P<journal>S\.?\s*C\.?\s*C\.?|SCC)\s+(?P<page>\d{1,5})\b)",
    re.IGNORECASE,
)

# SCC OnLine: e.g. "(2023) SCC OnLine SC 255", "2022 SCC OnLine Del 456"
SCC_ONLINE_PATTERN = re.compile(
    r"(?:[\[\(]?(?P<year>19\d\d|20\d\d)[\]\)]?\s+(?P<journal>SCC\s+OnLine)\s+(?P<court>[A-Za-z]+)\s+(?P<number>\d{1,6})\b)",
    re.IGNORECASE,
)

# All India Reporter (AIR): e.g. "AIR 1967 SC 1643", "A.I.R. 1980 SC 1789", "AIR 1950 SC 27"
AIR_CITATION_PATTERN = re.compile(
    r"(?:(?P<journal>A\.?I\.?R\.?)\s+(?P<year>19\d\d|20\d\d)\s+(?P<court>S\.?\s*C\.?|SC|Supreme\s+Court|[A-Za-z]{3,10})\s+(?P<page>\d{1,5})\b)",
    re.IGNORECASE,
)

# Other Standard Reporters: e.g. "(2018) 4 GLR 234", "2019 (1) DLT 56"
OTHER_REPORTER_PATTERN = re.compile(
    r"(?:[\[\(]?(?P<year>19\d\d|20\d\d)[\]\)]?\s*(?:\((?P<volume>\d{1,3})\)|(?P<volume2>\d{1,3}))?\s*(?P<journal>SCALE|GLR|MLJ|DLT|Cri\s*LJ|Cr\.?\s*L\.?\s*J\.?|ITR|LLJ)\s+(?P<page>\d{1,5})\b)",
    re.IGNORECASE,
)


# 2. STATUTES AND ACTS

# Formal Acts with Enactment Year: e.g. "Prevention of Corruption Act, 1988", "Indian Penal Code, 1860"
FULL_STATUTE_PATTERN = re.compile(
    r"\b(?P<act_name>(?:Code\s+of\s+[A-Z][A-Za-z\s]+|[A-Z][A-Za-z0-9\(\)\-–—\']+(?:\s+(?:[A-Z][A-Za-z0-9\(\)\-–—\']+|of|and|for|in|the|to))*\s+(?:Act|Code|Ordinance|Rules|Regulations)))\s*,\s*(?P<year>18\d\d|19\d\d|20\d\d)\b",
)

# Constitutional reference
CONSTITUTION_PATTERN = re.compile(
    r"\b(?P<act_name>(?:The\s+)?Constitution\s+of\s+India)\b",
    re.IGNORECASE,
)

# Common Legal Statute Abbreviations
STATUTE_ABBREVIATIONS = {
    "IPC": "Indian Penal Code, 1860",
    "I.P.C.": "Indian Penal Code, 1860",
    "CRPC": "Code of Criminal Procedure, 1973",
    "CR.P.C.": "Code of Criminal Procedure, 1973",
    "CR. P. C.": "Code of Criminal Procedure, 1973",
    "CPC": "Code of Civil Procedure, 1908",
    "C.P.C.": "Code of Civil Procedure, 1908",
    "C. P. C.": "Code of Civil Procedure, 1908",
    "PMLA": "Prevention of Money Laundering Act, 2002",
    "P.M.L.A.": "Prevention of Money Laundering Act, 2002",
    "UAPA": "Unlawful Activities (Prevention) Act, 1967",
    "U.A.P.A.": "Unlawful Activities (Prevention) Act, 1967",
    "NI ACT": "Negotiable Instruments Act, 1881",
    "N.I. ACT": "Negotiable Instruments Act, 1881",
    "IBC": "Insolvency and Bankruptcy Code, 2016",
    "I.B.C.": "Insolvency and Bankruptcy Code, 2016",
    "EVIDENCE ACT": "Indian Evidence Act, 1872",
    "INDIAN EVIDENCE ACT": "Indian Evidence Act, 1872",
}

STATUTE_ABBR_PATTERN = re.compile(
    r"\b(?P<abbr>I\.?P\.?C\.?|CR\.?\s*P\.?\s*C\.?|C\.?\s*P\.?\s*C\.?|P\.?M\.?L\.?A\.?|U\.?A\.?P\.?A\.?|N\.?I\.?\s+ACT|I\.?B\.?C\.?|INDIAN\s+EVIDENCE\s+ACT|EVIDENCE\s+ACT)\b",
    re.IGNORECASE,
)


# 3. SECTION REFERENCES

# Section references: e.g. "Section 302", "Sections 420, 465", "u/s. 13(2)", "ss. 44, 45", "u/s 120B r/w 34"
SECTION_PATTERN = re.compile(
    r"\b(?P<prefix>u\/ss?\.?|u\/s|sections?|sec\.?|ss\.?|s\.)\s*(?P<number>\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*(?:\s*(?:,|r\/w|and|to|-)\s*\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*)*)(?:\b|(?<=\)))",
    re.IGNORECASE,
)

# Constitutional Articles: e.g. "Article 21", "Articles 14, 19 and 21", "Art. 39A", "Art 226", "Article 19(1)(a)"
ARTICLE_PATTERN = re.compile(
    r"\b(?P<prefix>articles?|arts?\.?)\s*(?P<number>\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*(?:\s*(?:,|and|to|-)\s*\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*)*)(?:\b|(?<=\)))",
    re.IGNORECASE,
)

# Orders and Rules: e.g. "Order VII Rule 11", "Order XXXIX Rules 1 and 2", "Order 7 Rule 11"
ORDER_RULE_PATTERN = re.compile(
    r"\b(?P<prefix>Order)\s+(?P<order>[IVXLCDM\d]+)\s+(?P<rule_prefix>Rules?|R\.)\s+(?P<rule>\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*(?:\s*(?:,|and|to)\s*\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*)*)(?:\b|(?<=\)))",
    re.IGNORECASE,
)

# Standalone Rules: e.g. "Rule 9(2)", "Rules 4 and 5"
STANDALONE_RULE_PATTERN = re.compile(
    r"\b(?P<prefix>Rules?|r\.)\s+(?P<number>\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*(?:\s*(?:,|and|to)\s*\d+[A-Za-z]*(?:\([a-zA-Z0-9]+\))*)*)(?:\b|(?<=\)))",
    re.IGNORECASE,
)
