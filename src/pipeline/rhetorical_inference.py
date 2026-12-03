"""
LawLingo Rhetorical Role Inference Service.

Loads fine-tuned InLegalBERT / Transformer Sequence Classification checkpoints
and classifies legal judgment paragraphs into the 7 canonical discourse roles:
FACTS, ISSUES, ARGUMENTS, EVIDENCE, REASONING, DECISION, PROCEDURAL.

Provides confidence scores, softmax probability distributions, and paragraph position tracking.
"""

import os
import logging
from typing import List, Dict, Any, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.models.rhetorical.metrics import CANONICAL_ROLES, ROLE2ID, ID2ROLE

logger = logging.getLogger("LawLingo.Rhetorical")


def get_default_device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


class RhetoricalRoleInferenceService:
    """
    Production-grade inference engine for Rhetorical Role Sequence Classification.
    """

    def __init__(
        self,
        model_name_or_path: str = "models/rhetorical_roles_inlegalbert/best_tuned_checkpoint",
        device: Optional[torch.device] = None,
        max_length: int = 512,
    ):
        self.model_name_or_path = model_name_or_path
        self.device = device or get_default_device()
        self.max_length = max_length

        logger.info(f"Initializing RhetoricalRoleInferenceService from: {model_name_or_path} (device={self.device})")

        try:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_name_or_path)
        except Exception as e:
            logger.warning(f"Failed to load checkpoint from {model_name_or_path}: {e}. Falling back to default architecture.")
            fallback = "sentence-transformers/all-MiniLM-L6-v2"
            self.tokenizer = AutoTokenizer.from_pretrained(fallback)
            self.model = AutoModelForSequenceClassification.from_pretrained(
                fallback,
                num_labels=len(CANONICAL_ROLES),
                id2label=ID2ROLE,
                label2id=ROLE2ID,
                ignore_mismatched_sizes=True,
            )

        self.model.to(self.device)
        self.model.eval()
        self.id2role = getattr(self.model.config, "id2label", ID2ROLE)
        self.id2role = {int(k): v for k, v in self.id2role.items()}
        logger.info(f"Rhetorical Role model loaded successfully with {len(self.id2role)} roles.")

    def predict_text(self, text: str) -> Dict[str, Any]:
        """Alias for classify_paragraph() for uniform inference API."""
        return self.classify_paragraph(paragraph_text=text)

    def classify_paragraph(
        self,
        paragraph_text: str,
        paragraph_index: int = 0,
        source_reference: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Classifies a single legal paragraph into its primary rhetorical role.

        Args:
            paragraph_text: Raw text of the paragraph.
            paragraph_index: 0-indexed position of the paragraph in the judgment.
            source_reference: Optional document ID or provenance reference.

        Returns:
            Dictionary containing:
            - primary_role: str ('FACTS', 'ISSUES', etc.)
            - confidence: float [0.0 - 1.0]
            - role_distribution: Dict[role, probability]
            - paragraph_index: int
            - source: str
        """
        if not paragraph_text or not isinstance(paragraph_text, str) or not paragraph_text.strip():
            dist_empty = {role: 0.0 for role in CANONICAL_ROLES}
            return {
                "primary_role": "PROCEDURAL",
                "predicted_role": "PROCEDURAL",
                "confidence": 0.0,
                "role_distribution": dist_empty,
                "probabilities": dist_empty,
                "paragraph_index": paragraph_index,
                "source": source_reference or "neural_rhetorical",
            }

        try:
            enc = self.tokenizer(
                paragraph_text,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )

            input_ids = enc["input_ids"].to(self.device)
            attention_mask = enc["attention_mask"].to(self.device)

            with torch.no_grad():
                outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
                logits = outputs.logits.squeeze(0)
                probs = torch.softmax(logits, dim=-1).cpu().tolist()
                pred_idx = torch.argmax(logits, dim=-1).item()

            primary_role = self.id2role.get(pred_idx, "PROCEDURAL")
            confidence = round(float(probs[pred_idx]), 4)

            distribution = {
                self.id2role.get(i, f"ROLE_{i}"): round(float(p), 4)
                for i, p in enumerate(probs)
            }

            return {
                "primary_role": primary_role,
                "predicted_role": primary_role,
                "confidence": confidence,
                "role_distribution": distribution,
                "probabilities": distribution,
                "paragraph_index": paragraph_index,
                "source": source_reference or "neural_rhetorical",
            }

        except Exception as e:
            logger.error(f"Error during rhetorical role inference: {e}", exc_info=True)
            dist_empty = {role: 0.0 for role in CANONICAL_ROLES}
            return {
                "primary_role": "PROCEDURAL",
                "predicted_role": "PROCEDURAL",
                "confidence": 0.0,
                "role_distribution": dist_empty,
                "probabilities": dist_empty,
                "paragraph_index": paragraph_index,
                "source": source_reference or "neural_rhetorical",
                "error": str(e),
            }

    def classify_batch(
        self,
        paragraphs: List[str],
        source_reference: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Classifies a list of paragraphs in sequential order.
        """
        results = []
        for idx, para in enumerate(paragraphs):
            res = self.classify_paragraph(
                paragraph_text=para,
                paragraph_index=idx,
                source_reference=source_reference,
            )
            results.append(res)
        return results

