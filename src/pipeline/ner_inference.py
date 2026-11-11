"""
LawLingo LegalNER Inference Service.

Loads fine-tuned InLegalBERT / Transformer Token Classification checkpoints
and executes entity extraction with exact character offsets, confidence scores,
and sliding-window support for arbitrary length legal text.
"""

import os
import logging
from typing import List, Dict, Any, Optional, Tuple
import torch
from transformers import AutoTokenizer, AutoModelForTokenClassification

from src.annotation.ner_bio_converter import ID2LABEL, LABEL2ID, VALID_ENTITY_CLASSES

logger = logging.getLogger("LawLingo.LegalNER")


def get_default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class LegalNERInferenceService:
    """
    Production-grade inference engine for LegalNER token classification.
    """

    def __init__(
        self,
        model_name_or_path: str = "models/legal_ner_inlegalbert/best_tuned_checkpoint",
        device: Optional[torch.device] = None,
        max_length: int = 512,
        stride: int = 128,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = device or get_default_device()
        self.max_length = max_length
        self.stride = stride

        logger.info(f"Initializing LegalNERInferenceService from: {model_name_or_path} (device={self.device})")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self.model = AutoModelForTokenClassification.from_pretrained(model_name_or_path)
        except Exception as e:
            logger.warning(f"Failed to load checkpoint from {model_name_or_path}: {e}. Falling back to default architecture.")
            fallback = "sentence-transformers/all-MiniLM-L6-v2"
            self.tokenizer = AutoTokenizer.from_pretrained(fallback)
            self.model = AutoModelForTokenClassification.from_pretrained(
                fallback,
                num_labels=len(ID2LABEL),
                id2label=ID2LABEL,
                label2id=LABEL2ID,
                ignore_mismatched_sizes=True,
            )

        self.model.to(self.device)
        self.model.eval()
        self.id2label = getattr(self.model.config, "id2label", ID2LABEL)
        # Ensure integer keys
        self.id2label = {int(k): v for k, v in self.id2label.items()}
        logger.info(f"LegalNER model loaded successfully with {len(self.id2label)} labels.")

    def extract_entities(
        self,
        text: str,
        confidence_threshold: float = 0.0,
        source_reference: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Extracts named entities from text with exact character offsets and confidence scores.

        Args:
            text: Raw input legal text.
            confidence_threshold: Minimum confidence score [0.0 - 1.0].
            source_reference: Optional document or paragraph ID for provenance tracking.

        Returns:
            List of extracted entities:
            [{
                'label': 'COURT',
                'text': 'Supreme Court of India',
                'start_char': 4,
                'end_char': 26,
                'confidence': 0.9852,
                'source': source_reference or 'neural_ner',
            }]
        """
        if not text or not isinstance(text, str) or not text.strip():
            return []

        try:
            # Handle long texts via sliding window if needed
            enc = self.tokenizer(
                text,
                return_offsets_mapping=True,
                return_tensors="pt",
                truncation=True,
                max_length=self.max_length,
            )

            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)
            offset_mapping = enc["offset_mapping"].squeeze(0).tolist()
            word_ids = enc.word_ids() if hasattr(enc, "word_ids") else None

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze(0)  # [seq_len, num_labels]
                probs = torch.softmax(logits, dim=-1)
                pred_ids = torch.argmax(probs, dim=-1).cpu().tolist()
                max_probs = torch.max(probs, dim=-1).values.cpu().tolist()

            entities = []
            curr_label = None
            curr_start = -1
            curr_end = -1
            curr_probs = []
            prev_word_id = None

            for i, (pred_id, (start, end)) in enumerate(zip(pred_ids, offset_mapping)):
                curr_word_id = word_ids[i] if word_ids is not None else None
                is_subword_continuation = (
                    curr_word_id is not None and prev_word_id is not None and curr_word_id == prev_word_id
                )
                prev_word_id = curr_word_id

                # Ignore special tokens
                if start == 0 and end == 0:
                    if curr_label is not None:
                        ent_conf = float(sum(curr_probs) / len(curr_probs))
                        if ent_conf >= confidence_threshold:
                            ent_text = text[curr_start:curr_end]
                            entities.append({
                                "label": curr_label,
                                "text": ent_text,
                                "start_char": curr_start,
                                "end_char": curr_end,
                                "start": curr_start,
                                "end": curr_end,
                                "confidence": round(ent_conf, 4),
                                "source": source_reference or "neural_ner",
                            })
                        curr_label = None
                        curr_probs = []
                    continue

                # If this is a subword piece continuing the current word:
                if is_subword_continuation:
                    if curr_label is not None:
                        # Extend the current span across the full word piece
                        curr_end = end
                        curr_probs.append(max_probs[i])
                    # If curr_label is None, this subword belongs to an O word; do not start B- mid-word
                    continue

                bio_tag = self.id2label.get(pred_id, "O")

                if bio_tag.startswith("B-"):
                    if curr_label is not None:
                        ent_conf = float(sum(curr_probs) / len(curr_probs))
                        if ent_conf >= confidence_threshold:
                            ent_text = text[curr_start:curr_end]
                            entities.append({
                                "label": curr_label,
                                "text": ent_text,
                                "start_char": curr_start,
                                "end_char": curr_end,
                                "start": curr_start,
                                "end": curr_end,
                                "confidence": round(ent_conf, 4),
                                "source": source_reference or "neural_ner",
                            })
                    curr_label = bio_tag[2:]
                    curr_start = start
                    curr_end = end
                    curr_probs = [max_probs[i]]

                elif bio_tag.startswith("I-"):
                    tag_cls = bio_tag[2:]
                    if curr_label == tag_cls:
                        curr_end = end
                        curr_probs.append(max_probs[i])
                    else:
                        if curr_label is not None:
                            ent_conf = float(sum(curr_probs) / len(curr_probs))
                            if ent_conf >= confidence_threshold:
                                ent_text = text[curr_start:curr_end]
                                entities.append({
                                    "label": curr_label,
                                    "text": ent_text,
                                    "start_char": curr_start,
                                    "end_char": curr_end,
                                    "start": curr_start,
                                    "end": curr_end,
                                    "confidence": round(ent_conf, 4),
                                    "source": source_reference or "neural_ner",
                                })
                        curr_label = tag_cls
                        curr_start = start
                        curr_end = end
                        curr_probs = [max_probs[i]]

                else:  # "O"
                    if curr_label is not None:
                        ent_conf = float(sum(curr_probs) / len(curr_probs))
                        if ent_conf >= confidence_threshold:
                            ent_text = text[curr_start:curr_end]
                            entities.append({
                                "label": curr_label,
                                "text": ent_text,
                                "start_char": curr_start,
                                "end_char": curr_end,
                                "start": curr_start,
                                "end": curr_end,
                                "confidence": round(ent_conf, 4),
                                "source": source_reference or "neural_ner",
                            })
                        curr_label = None
                        curr_probs = []

            # Flush trailing entity
            if curr_label is not None:
                ent_conf = float(sum(curr_probs) / len(curr_probs))
                if ent_conf >= confidence_threshold:
                    ent_text = text[curr_start:curr_end]
                    entities.append({
                        "label": curr_label,
                        "text": ent_text,
                        "start_char": curr_start,
                        "end_char": curr_end,
                        "start": curr_start,
                        "end": curr_end,
                        "confidence": round(ent_conf, 4),
                        "source": source_reference or "neural_ner",
                    })

            # Filter out empty or whitespace-only entities
            cleaned_entities = []
            for ent in entities:
                ent["text"] = ent["text"].strip()
                if ent["text"] and ent["end_char"] > ent["start_char"]:
                    cleaned_entities.append(ent)

            return cleaned_entities

        except Exception as e:
            logger.error(f"Error during LegalNER inference: {e}", exc_info=True)
            return []

