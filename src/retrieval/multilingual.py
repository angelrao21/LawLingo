"""
src/retrieval/multilingual.py - Transparent Multilingual Query & Summary Translation Helper.

Translates Hindi (hi) and Spanish (es) legal queries to English prior to English-trained
retrieval, and optionally translates extractive summaries back to Hindi/Spanish while
preserving all statutory citations, section numbers, and case references verbatim.

Disclosure: LawLingo's underlying NLP models (all-MiniLM-L6-v2, LegalNER, Rhetorical Roles)
and corpus (2,488 Indian Supreme Court judgments) are English-only. Live translation uses
the configured LLM when available; otherwise, a deterministic legal glossary fallback is used
and explicitly labeled.
"""

import re
from typing import Any, Dict, Optional

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
SPANISH_HINT_RE = re.compile(
    r"[áéíóúñü¿¡]|\b(fianza|apelaci[oó]n|petici[oó]n|corte|suprema|art[ií]culo|secci[oó]n|"
    r"contrato|evidencia|anulaci[oó]n|condena|derechos|propiedad|divorcio|impuesto|arresto)\b",
    re.IGNORECASE,
)

# Curated deterministic legal glossary (sorted longest-first at lookup time)
HI_TO_EN = {
    "उच्चतम न्यायालय": "Supreme Court",
    "सर्वोच्च न्यायालय": "Supreme Court",
    "मौलिक अधिकार": "fundamental rights",
    "निवारक निरोध": "preventive detention",
    "भूमि अधिग्रहण": "land acquisition",
    "चेक बाउंस": "cheque dishonour Section 138 NI Act",
    "अग्रिम जमानत": "anticipatory bail",
    "जमानत याचिका": "bail petition",
    "दंड प्रक्रिया संहिता": "CrPC",
    "भारतीय दंड संहिता": "IPC",
    "संविधान": "Constitution",
    "अनुच्छेद": "Article",
    "धारा": "Section",
    "जमानत": "bail",
    "याचिका": "petition",
    "अपील": "appeal",
    "रद्द": "quashing",
    "दोषसिद्धि": "conviction",
    "बरी": "acquittal",
    "हत्या": "murder",
    "दहेज": "dowry",
    "गिरफ्तारी": "arrest",
    "तलाक": "divorce",
    "गुजारा भत्ता": "maintenance",
    "संपत्ति": "property",
    "अनुबंध": "contract",
    "मुआवजा": "compensation",
    "सबूत": "evidence",
    "साक्ष्य": "evidence",
    "गवाह": "witness",
    "अंतरिम": "interim",
    "न्यायालय": "court",
    "निर्णय": "judgment",
    "अधिनियम": "Act",
    "कर": "tax",
    "किराया": "rent",
    "धोखाधड़ी": "cheating fraud",
    "मानहानि": "defamation",
    "मादक पदार्थ": "NDPS narcotics",
    "धन शोधन": "PMLA money laundering",
}

ES_TO_EN = {
    "corte suprema": "Supreme Court",
    "tribunal supremo": "Supreme Court",
    "derechos fundamentales": "fundamental rights",
    "detención preventiva": "preventive detention",
    "adquisición de tierras": "land acquisition",
    "libertad bajo fianza": "bail",
    "fianza anticipada": "anticipatory bail",
    "cheque sin fondos": "cheque dishonour Section 138 NI Act",
    "constitución": "Constitution",
    "artículo": "Article",
    "articulo": "Article",
    "sección": "Section",
    "seccion": "Section",
    "fianza": "bail",
    "petición": "petition",
    "peticion": "petition",
    "apelación": "appeal",
    "apelacion": "appeal",
    "anulación": "quashing",
    "anulacion": "quashing",
    "condena": "conviction",
    "absolución": "acquittal",
    "homicidio": "murder",
    "asesinato": "murder",
    "arresto": "arrest",
    "detención": "detention",
    "divorcio": "divorce",
    "pensión alimenticia": "maintenance",
    "propiedad": "property",
    "contrato": "contract",
    "indemnización": "compensation",
    "evidencia": "evidence",
    "prueba": "evidence",
    "testigo": "witness",
    "interino": "interim",
    "tribunal": "court",
    "sentencia": "judgment",
    "ley": "Act",
    "impuesto": "tax",
    "alquiler": "rent",
    "fraude": "fraud",
    "difamación": "defamation",
    "narcóticos": "NDPS narcotics",
    "lavado de dinero": "PMLA money laundering",
}

EN_TO_HI = {v.lower(): k for k, v in HI_TO_EN.items() if " " not in v or v in ("Supreme Court", "fundamental rights", "preventive detention", "land acquisition")}
EN_TO_ES = {v.lower(): k for k, v in ES_TO_EN.items() if " " not in v or v in ("Supreme Court", "fundamental rights", "preventive detention", "land acquisition")}


def detect_language(text: str, hint: Optional[str] = None) -> str:
    if hint in ("en", "hi", "es"):
        if hint == "en" and DEVANAGARI_RE.search(text or ""):
            return "hi"
        return hint
    if DEVANAGARI_RE.search(text or ""):
        return "hi"
    if SPANISH_HINT_RE.search(text or ""):
        return "es"
    return "en"


def _apply_glossary(text: str, mapping: Dict[str, str], case_insensitive: bool = False) -> str:
    out = text
    for src in sorted(mapping.keys(), key=len, reverse=True):
        tgt = mapping[src]
        if case_insensitive:
            out = re.sub(rf"(?i)\b{re.escape(src)}\b", tgt, out)
        else:
            out = out.replace(src, tgt)
    return re.sub(r"\s+", " ", out).strip()


def translate_legal_text(
    text: str,
    target_lang: str = "en",
    source_lang: Optional[str] = None,
    llm_client: Any = None,
) -> Dict[str, Any]:
    """
    Translate legal query or summary text transparently with live LLM (if available)
    or deterministic offline legal glossary fallback.
    """
    clean = (text or "").strip()
    detected_src = detect_language(clean, source_lang)

    if not clean or detected_src == target_lang:
        return {
            "original_text": clean,
            "translated_text": clean,
            "source_lang": detected_src,
            "target_lang": target_lang,
            "translation_used": False,
            "translation_mode": "none",
            "disclaimer": None,
        }

    # Try live LLM translation first if configured
    if llm_client is not None and getattr(llm_client, "is_configured", lambda: False)():
        lang_names = {"en": "English", "hi": "Hindi", "es": "Spanish"}
        prompt = (
            f"Translate the following legal text from {lang_names.get(detected_src, detected_src)} "
            f"to {lang_names.get(target_lang, target_lang)}. "
            "Preserve all statute names, section numbers, article numbers, and case citations verbatim. "
            "Return ONLY the translated text without commentary.\n\n"
            f"Text: {clean}"
        )
        try:
            resp = llm_client.generate_text(
                prompt,
                system_prompt="You are a precise legal translator for Indian Supreme Court research.",
                temperature=0.0,
                max_output_tokens=512,
            )
            if resp and getattr(resp, "text", "").strip():
                return {
                    "original_text": clean,
                    "translated_text": resp.text.strip(),
                    "source_lang": detected_src,
                    "target_lang": target_lang,
                    "translation_used": True,
                    "translation_mode": "live_llm_translation",
                    "disclaimer": (
                        "Translated via live Gemini API for cross-lingual usability. "
                        "Underlying retrieval, NER, and Rhetorical Role models are trained on English judgments only."
                    ),
                }
        except Exception:
            pass

    # Deterministic offline legal glossary fallback
    if detected_src == "hi" and target_lang == "en":
        translated = _apply_glossary(clean, HI_TO_EN, case_insensitive=False)
    elif detected_src == "es" and target_lang == "en":
        translated = _apply_glossary(clean, ES_TO_EN, case_insensitive=True)
    elif detected_src == "en" and target_lang == "hi":
        translated = _apply_glossary(clean, EN_TO_HI, case_insensitive=True)
    elif detected_src == "en" and target_lang == "es":
        translated = _apply_glossary(clean, EN_TO_ES, case_insensitive=True)
    else:
        translated = clean

    return {
        "original_text": clean,
        "translated_text": translated,
        "source_lang": detected_src,
        "target_lang": target_lang,
        "translation_used": True,
        "translation_mode": "offline_glossary_fallback",
        "disclaimer": (
            "Offline legal glossary translation applied (live LLM translation unavailable or quota exhausted). "
            "Underlying retrieval, NER, and Rhetorical Role models are English-only; original citations remain verbatim."
        ),
    }
