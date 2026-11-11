"""
LawLingo LegalNER BIO Converter.

Converts character-level span annotations into token-level BIO tags using Hugging Face
Fast Tokenizers with exact offset mappings, supporting InLegalBERT and baseline transformers.
"""

from typing import Dict, List, Any, Optional, Tuple, Set
import logging

logger = logging.getLogger(__name__)

# Canonical LawLingo 8 Legal Entity Classes
VALID_ENTITY_CLASSES: Set[str] = {
    "PERSON",
    "ORGANIZATION",
    "LOCATION",
    "COURT",
    "STATUTE",
    "SECTION",
    "CASE_CITATION",
    "DATE",
}

# Label-to-ID and ID-to-Label mappings for standard BIO scheme
def build_bio_label_maps(entity_classes: Optional[Set[str]] = None) -> Tuple[Dict[str, int], Dict[int, str]]:
    classes = sorted(list(entity_classes or VALID_ENTITY_CLASSES))
    label2id = {"O": 0}
    idx = 1
    for cls in classes:
        label2id[f"B-{cls}"] = idx
        idx += 1
        label2id[f"I-{cls}"] = idx
        idx += 1
    id2label = {v: k for k, v in label2id.items()}
    return label2id, id2label


LABEL2ID, ID2LABEL = build_bio_label_maps(VALID_ENTITY_CLASSES)


def validate_character_spans(text: str, spans: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Validates that spans are well-formed, non-overlapping, strictly within text boundaries,
    and match the underlying character slice text[start:end].
    """
    if not spans:
        return []

    valid_spans = []
    text_len = len(text)

    # Sort spans by start offset, then end offset
    sorted_spans = sorted(spans, key=lambda s: (s.get("start", -1), s.get("end", -1)))
    last_end = -1

    for s in sorted_spans:
        start = s.get("start")
        end = s.get("end")
        label = s.get("label")
        span_text = s.get("text", "")

        if start is None or end is None or label is None:
            logger.warning(f"Skipping malformed span missing keys: {s}")
            continue

        if not isinstance(start, int) or not isinstance(end, int):
            logger.warning(f"Skipping span with non-integer offsets: {s}")
            continue

        if start < 0 or end > text_len or start >= end:
            logger.warning(f"Skipping out-of-bounds span: {s} for text length {text_len}")
            continue

        actual_slice = text[start:end]
        if span_text and span_text != actual_slice:
            # Check if difference is trivial leading/trailing newline/whitespace
            if span_text.strip() == actual_slice.strip():
                pass
            else:
                logger.warning(
                    f"Span text mismatch: expected '{span_text}', got slice '{actual_slice}'"
                )

        if start < last_end:
            logger.warning(f"Overlapping span detected and discarded: {s} overlaps prior end {last_end}")
            continue

        last_end = end
        valid_spans.append({
            "start": start,
            "end": end,
            "label": label,
            "text": actual_slice
        })

    return valid_spans


def convert_spans_to_bio(
    text: str,
    spans: List[Dict[str, Any]],
    tokenizer: Any,
    label2id: Optional[Dict[str, int]] = None,
    max_length: int = 512,
    ignore_special_tokens: bool = True,
) -> Dict[str, Any]:
    """
    Converts character-level span annotations into token-level BIO tags using a Hugging Face
    fast tokenizer offset mapping.

    Args:
        text: Raw sentence text.
        spans: List of span dicts with 'start', 'end', 'label', and 'text'.
        tokenizer: Hugging Face PreTrainedTokenizerFast instance.
        label2id: Dict mapping BIO string tags to integer IDs.
        max_length: Maximum sequence length.
        ignore_special_tokens: If True, sets bio_ids for special tokens to -100 (PyTorch CrossEntropyLoss ignore_index).

    Returns:
        Dict with input_ids, attention_mask, offset_mapping, tokens, bio_tags, and bio_ids.
    """
    if label2id is None:
        label2id = LABEL2ID

    valid_spans = validate_character_spans(text, spans)

    encoding = tokenizer(
        text,
        max_length=max_length,
        padding=False,
        truncation=True,
        return_offsets_mapping=True,
    )

    input_ids = encoding["input_ids"]
    attention_mask = encoding["attention_mask"]
    offset_mapping = encoding["offset_mapping"]
    tokens = tokenizer.convert_ids_to_tokens(input_ids)

    bio_tags: List[str] = []
    bio_ids: List[int] = []

    # Pointer to track which span is currently active
    active_span_idx = 0
    num_spans = len(valid_spans)
    prev_span_idx = -1

    for i, (tok_start, tok_end) in enumerate(offset_mapping):
        # Special tokens (CLS, SEP, PAD) or zero-length offsets
        if tok_start == tok_end:
            bio_tags.append("O")
            bio_ids.append(-100 if ignore_special_tokens else label2id.get("O", 0))
            continue

        matched_span = None
        matched_idx = -1

        # Check candidate spans
        for s_idx in range(active_span_idx, num_spans):
            sp = valid_spans[s_idx]
            sp_start, sp_end = sp["start"], sp["end"]

            # If current token is past this span, advance active pointer
            if tok_start >= sp_end:
                active_span_idx = s_idx + 1
                continue

            # Token intersects with span
            if max(tok_start, sp_start) < min(tok_end, sp_end):
                matched_span = sp
                matched_idx = s_idx
                break
            elif tok_end <= sp_start:
                # Token is before this span; since spans are sorted, no need to check further
                break

        if matched_span is not None:
            lbl = matched_span["label"]
            # If this is the start of this span or previous token was not in this span
            if matched_idx != prev_span_idx:
                tag = f"B-{lbl}"
            else:
                tag = f"I-{lbl}"
            prev_span_idx = matched_idx
        else:
            tag = "O"
            prev_span_idx = -1

        bio_tags.append(tag)
        bio_ids.append(label2id.get(tag, 0))

    return {
        "text": text,
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "offset_mapping": offset_mapping,
        "tokens": tokens,
        "bio_tags": bio_tags,
        "bio_ids": bio_ids,
        "span_count": len(valid_spans),
    }


def reconstruct_spans_from_bio(
    text: str,
    tokens: List[str],
    bio_tags: List[str],
    offset_mapping: List[Tuple[int, int]],
) -> List[Dict[str, Any]]:
    """
    Reconstructs character-level spans from token-level BIO tags and offset mapping.
    Ensures mathematical round-trip consistency between character and token representations.
    """
    reconstructed: List[Dict[str, Any]] = []
    current_label = None
    current_start = -1
    current_end = -1

    for token, tag, (tok_start, tok_end) in zip(tokens, bio_tags, offset_mapping):
        if tok_start == tok_end:
            continue

        if tag.startswith("B-"):
            # Flush previous span if open
            if current_label is not None:
                reconstructed.append({
                    "start": current_start,
                    "end": current_end,
                    "label": current_label,
                    "text": text[current_start:current_end]
                })
            current_label = tag[2:]
            current_start = tok_start
            current_end = tok_end
        elif tag.startswith("I-"):
            tag_label = tag[2:]
            if current_label == tag_label:
                # Extend current span
                current_end = max(current_end, tok_end)
            else:
                # Malformed I- tag without preceding B- or label mismatch: treat as new span
                if current_label is not None:
                    reconstructed.append({
                        "start": current_start,
                        "end": current_end,
                        "label": current_label,
                        "text": text[current_start:current_end]
                    })
                current_label = tag_label
                current_start = tok_start
                current_end = tok_end
        else:  # 'O'
            if current_label is not None:
                reconstructed.append({
                    "start": current_start,
                    "end": current_end,
                    "label": current_label,
                    "text": text[current_start:current_end]
                })
                current_label = None
                current_start = -1
                current_end = -1

    # Flush final span if still open
    if current_label is not None:
        reconstructed.append({
            "start": current_start,
            "end": current_end,
            "label": current_label,
            "text": text[current_start:current_end]
        })

    return reconstructed


def batch_convert_to_bio(
    records: List[Dict[str, Any]],
    tokenizer: Any,
    span_field: str = "verified_entity_spans",
    fallback_span_field: str = "suggested_spans",
    use_fallback_if_empty: bool = False,
    max_length: int = 512,
) -> List[Dict[str, Any]]:
    """
    Converts a batch of dataset records into fast-tokenizer tokenized BIO datasets.
    """
    import json
    results = []
    for r in records:
        text = r.get("text", "")
        spans_raw = r.get(span_field)
        if not spans_raw and use_fallback_if_empty:
            spans_raw = r.get(fallback_span_field)

        if isinstance(spans_raw, str):
            try:
                spans = json.loads(spans_raw)
            except Exception:
                spans = []
        elif isinstance(spans_raw, list):
            spans = spans_raw
        else:
            spans = []

        bio_res = convert_spans_to_bio(text, spans, tokenizer, max_length=max_length)
        bio_res["example_id"] = r.get("example_id")
        bio_res["document_key"] = r.get("document_key")
        bio_res["split"] = r.get("split")
        results.append(bio_res)
    return results
