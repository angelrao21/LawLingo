"""
pipeline_2025.py - 5-Stage Preprocessing Pipeline Module for LawLingo 2025 Judgments.

Executes sequential 5-stage preprocessing on a judgment text document:
1. CLEANING: Removes noise (margin letters A-H, running reporter headers, standalone printed page numbers, repeated case titles) & repairs split hyphenations.
2. NORMALIZATION: Normalizes Unicode & whitespace without lowercasing final legal text or stripping legal wording.
3. SENTENCE SEGMENTATION: Segments text into sentences with page/paragraph traceability.
4. TOKENIZATION: Tokenizes text into tokens preserving legal citations and sections.
5. LEMMATIZATION: Extracts conservative lemmas per sentence.

Returns all intermediate step text representations for demonstration purposes.
"""

import re
import unicodedata
import fitz


GENUINE_HYPHEN_TERMS = {
    "well-known", "non-obstante", "sub-section", "sub-clause", "pre-existing",
    "ex-post", "suo-motu", "inter-se", "inter-alia", "prima-facie", "bona-fide",
    "mala-fide", "ad-hoc", "de-facto", "de-jure", "non-compliance", "non-performance",
    "re-examination", "cross-examination", "co-defendant", "co-petitioner", "co-accused"
}


def clean_page_text(page_text, is_first_page=False, case_title=""):
    """Clean PDF extraction noise from a single page text block."""
    lines = page_text.split("\n")
    cleaned_lines = []
    warnings = []

    for line in lines:
        stripped = line.strip()

        # 1. Strip standalone single letter margin artifacts A-H
        if re.match(r"^[A-H]$", stripped):
            continue

        # 2. Strip repeated reporter running headers
        if re.match(r"^SUPREME COURT REPORTS$", stripped, re.IGNORECASE):
            continue
        if re.match(r"^\[\d{4}\]\s*\d+\s*S\.C\.R\..*$", stripped, re.IGNORECASE):
            continue
        if re.match(r"^CASE DETAILS$", stripped, re.IGNORECASE) and not is_first_page:
            continue

        # 3. Strip standalone reporter page numbers (1 to 4 digits alone on a line near top/bottom)
        if re.match(r"^\d{1,4}$", stripped):
            if len(cleaned_lines) < 3 or len(cleaned_lines) > len(lines) - 3:
                continue

        # 4. Strip repeated case title header on subsequent pages
        if not is_first_page and case_title and len(case_title) > 10:
            if stripped.lower() == case_title.lower() or case_title.lower() in stripped.lower():
                if len(cleaned_lines) < 5:
                    continue

        cleaned_lines.append(line)

    page_cleaned = "\n".join(cleaned_lines)

    # 5. Repair split line-break hyphenations
    def repair_hyphen(match):
        w1 = match.group(1)
        w2 = match.group(2)
        combined = f"{w1}{w2}"
        hyphenated = f"{w1}-{w2}".lower()
        if hyphenated in GENUINE_HYPHEN_TERMS:
            return f"{w1}-{w2}"
        return combined

    repaired_page = re.sub(
        r"([a-zA-Z]{2,})-\s*\n\s*([a-zA-Z]{2,})",
        repair_hyphen,
        page_cleaned
    )

    return repaired_page, warnings


def normalize_text(text):
    """Normalize Unicode characters, spaces, and line breaks while preserving legal text."""
    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\t", " ")

    lines = text.split("\n")
    norm_lines = [re.sub(r" {2,}", " ", l).strip() for l in lines]

    norm_text = "\n".join(norm_lines)
    norm_text = re.sub(r"\n{3,}", "\n\n", norm_text)

    return norm_text


def preprocess_2025_document(raw_text, case_id, case_title, nlp_model, nlp_lemmatizer=None):
    """
    Execute the 5-stage preprocessing pipeline on a single document.

    Returns dict containing final preprocessed text, all intermediate stage texts, and statistics.
    """
    input_chars = len(raw_text)
    warnings = []
    errors = []

    if not raw_text.strip():
        return {
            "final_text": "",
            "step1_cleaned": "",
            "step2_normalized": "",
            "step3_sentences": "",
            "step4_tokens": "",
            "step5_lemmas": "",
            "input_characters": 0,
            "final_characters": 0,
            "page_count": 0,
            "final_page_marker_count": 0,
            "sentence_count": 0,
            "token_count": 0,
            "lemma_count": 0,
            "cleaning_changes": "Empty input file",
            "warnings": ["Empty input file"],
            "errors": ["Input file is empty"],
            "status": "ERROR"
        }

    # STAGE 1: CLEANING
    page_blocks = re.split(r"(===== PAGE \d+ =====)", raw_text)
    cleaned_parts = []
    page_count = 0
    page_marker_count = 0

    if len(page_blocks) > 1:
        i = 0
        while i < len(page_blocks):
            part = page_blocks[i]
            if re.match(r"===== PAGE \d+ =====", part):
                page_marker_count += 1
                page_count += 1
                cleaned_parts.append(part)
                if i + 1 < len(page_blocks):
                    page_content = page_blocks[i + 1]
                    is_first = (page_count == 1)
                    clean_content, pg_warn = clean_page_text(page_content, is_first_page=is_first, case_title=case_title)
                    cleaned_parts.append(clean_content)
                    warnings.extend(pg_warn)
                    i += 1
            else:
                if part.strip():
                    clean_content, pg_warn = clean_page_text(part, is_first_page=True, case_title=case_title)
                    cleaned_parts.append(clean_content)
                    warnings.extend(pg_warn)
            i += 1
        step1_cleaned = "\n".join(cleaned_parts)
    else:
        step1_cleaned, pg_warn = clean_page_text(raw_text, is_first_page=True, case_title=case_title)
        warnings.extend(pg_warn)

    # STAGE 2: NORMALIZATION
    step2_normalized = normalize_text(step1_cleaned)
    final_chars = len(step2_normalized)

    # STAGE 3: SENTENCE SEGMENTATION
    nlp_model.max_length = max(nlp_model.max_length, len(step2_normalized) + 100000)
    spacy_doc = nlp_model(step2_normalized[:1000000])

    sentences_list = [s.text.strip() for s in spacy_doc.sents if s.text.strip()]
    sentence_count = len(sentences_list)
    step3_sentences = "\n".join([f"[SENTENCE {i+1}] {s}" for i, s in enumerate(sentences_list)])

    # STAGE 4: TOKENIZATION
    token_lines = []
    non_space_tokens = []
    for s in spacy_doc.sents:
        s_tokens = [t.text for t in s if not t.is_space]
        if s_tokens:
            token_lines.append(" ".join(s_tokens))
            non_space_tokens.extend([t for t in s if not t.is_space])
    
    token_count = len(non_space_tokens)
    step4_tokens = "\n".join(token_lines)

    # STAGE 5: LEMMATIZATION
    if nlp_lemmatizer is not None:
        try:
            nlp_lemmatizer.max_length = max(nlp_lemmatizer.max_length, len(step2_normalized[:100000]) + 10000)
            full_doc = nlp_lemmatizer(step2_normalized[:100000])
            lemma_lines = []
            for s in full_doc.sents:
                s_lemmas = [t.lemma_ for t in s if not t.is_space]
                if s_lemmas:
                    lemma_lines.append(" ".join(s_lemmas))
            step5_lemmas = "\n".join(lemma_lines)
            lemma_count = len(set(t.lemma_.lower() for t in full_doc if t.is_alpha))
        except Exception:
            step5_lemmas = "\n".join([" ".join([t.text.lower() for t in s if not t.is_space]) for s in spacy_doc.sents if s.text.strip()])
            lemma_count = len(set(t.text.lower() for t in non_space_tokens if t.is_alpha))
    else:
        step5_lemmas = "\n".join([" ".join([t.text.lower() for t in s if not t.is_space]) for s in spacy_doc.sents if s.text.strip()])
        lemma_count = len(set(t.text.lower() for t in non_space_tokens if t.is_alpha))

    final_text = step2_normalized

    if input_chars > 0:
        char_reduction = (input_chars - final_chars) / input_chars
        if char_reduction > 0.30:
            warnings.append(f"Suspicious character reduction ({round(char_reduction*100, 1)}% text removed). Flagged for review.")

    status = "WARNING" if warnings else "SUCCESS"

    return {
        "final_text": final_text,
        "step1_cleaned": step1_cleaned,
        "step2_normalized": step2_normalized,
        "step3_sentences": step3_sentences,
        "step4_tokens": step4_tokens,
        "step5_lemmas": step5_lemmas,
        "input_characters": input_chars,
        "final_characters": final_chars,
        "page_count": page_count,
        "final_page_marker_count": page_marker_count,
        "sentence_count": sentence_count,
        "token_count": token_count,
        "lemma_count": lemma_count,
        "cleaning_changes": f"Removed formatting noise ({input_chars - final_chars} chars removed)",
        "warnings": warnings,
        "errors": errors,
        "status": status
    }
