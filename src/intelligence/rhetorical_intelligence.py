"""
src/intelligence/rhetorical_intelligence.py - Rhetorical Intelligence Module for LawLingo.

Organizes judgment text and retrieved passages into functional legal discourse categories:
- FACTS: Factual background and chronology of disputes
- ISSUES: Substantive legal questions and points framed for determination
- ARGUMENTS: Contentions submitted by Appellants, Respondents, and Intervenors
- EVIDENCE: Testimonial, documentary, or forensic evidentiary records
- REASONING: Judicial ratio decidendi, statutory interpretation, precedent synthesis
- DECISION: Operative orders, rulings, directions, and final disposal
- PROCEDURAL: Formal notices, roster listings, procedural recitations

Preserves exact paragraph indices, character offsets, confidence scores, and probability
distributions. Explicitly marks neural classifications as unverified model predictions
to ensure legal and research integrity.
"""

import re
import logging
from typing import List, Dict, Any, Optional, Set

from src.pipeline.rhetorical_inference import RhetoricalRoleInferenceService
from src.pipeline.integrated_pipeline import split_judgment_into_paragraphs

logger = logging.getLogger("LawLingo.Intelligence.Rhetorical")

STANDARD_ROLES = [
    "FACTS",
    "ISSUES",
    "ARGUMENTS",
    "EVIDENCE",
    "REASONING",
    "DECISION",
    "PROCEDURAL",
]


class RhetoricalIntelligenceModule:
    """
    Rhetorical Discourse Organization Engine for LawLingo.
    """

    def __init__(
        self,
        rhetorical_service: Optional[RhetoricalRoleInferenceService] = None,
        model_path: str = "models/rhetorical_roles_inlegalbert/best_tuned_checkpoint",
        auto_load: bool = True,
    ):
        if rhetorical_service is not None:
            self.service = rhetorical_service
        elif auto_load:
            self.service = RhetoricalRoleInferenceService(model_name_or_path=model_path)
        else:
            self.service = None

    def organize_judgment_discourse(
        self,
        text: str,
        document_key: str,
        paragraphs: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """
        Segments and classifies judgment paragraphs into structured discourse sections.

        Parameters:
            text: Full text of the judgment.
            document_key: Canonical document identifier.
            paragraphs: Optional pre-segmented paragraphs with offsets.

        Returns:
            Dict containing organized paragraphs by role, summary distribution, and key discourse excerpts.
        """
        if not text or not text.strip():
            return {
                "document_key": document_key,
                "total_paragraphs": 0,
                "role_distribution": {},
                "discourse_sections": {role: [] for role in STANDARD_ROLES},
                "paragraphs": [],
            }

        # 1. Segment into paragraphs if not already provided
        paras = paragraphs or split_judgment_into_paragraphs(text)

        classified_paragraphs = []
        discourse_sections: Dict[str, List[Dict[str, Any]]] = {role: [] for role in STANDARD_ROLES}
        role_counts: Dict[str, int] = {role: 0 for role in STANDARD_ROLES}

        for p in paras:
            p_text = p["text"]
            p_idx = p["paragraph_index"]
            c_start = p["char_start"]
            c_end = p["char_end"]

            if self.service is not None:
                pred = self.service.classify_paragraph(
                    paragraph_text=p_text,
                    paragraph_index=p_idx,
                    source_reference=f"{document_key}_p{p_idx}",
                )
                primary_role = pred["primary_role"]
                confidence = float(pred["confidence"])
                distribution = pred["role_distribution"]
            else:
                primary_role = "PROCEDURAL"
                confidence = 0.0
                distribution = {r: (1.0 if r == "PROCEDURAL" else 0.0) for r in STANDARD_ROLES}

            if primary_role not in discourse_sections:
                discourse_sections[primary_role] = []
                role_counts[primary_role] = 0

            para_record = {
                "document_key": document_key,
                "paragraph_index": p_idx,
                "char_start": c_start,
                "char_end": c_end,
                "text": p_text,
                "primary_role": primary_role,
                "confidence": round(confidence, 4),
                "distribution": {k: round(v, 4) for k, v in distribution.items()},
                "verification_metadata": {
                    "is_legally_verified": False,
                    "status": "UNVERIFIED_MODEL_PREDICTION",
                    "model": "law-ai/InLegalBERT (Fine-Tuned Sequence Classifier)",
                    "disclaimer": "Predicted rhetorical label for academic indexing; not certified legal fact.",
                },
            }

            classified_paragraphs.append(para_record)
            discourse_sections[primary_role].append(para_record)
            role_counts[primary_role] += 1

        total_paras = len(classified_paragraphs)
        role_percentages = {
            role: round((count / total_paras) * 100, 2) if total_paras > 0 else 0.0
            for role, count in role_counts.items()
        }

        # 2. Extract Top Findings (highest confidence Reasoning & Decision paragraphs)
        top_reasoning = sorted(
            discourse_sections.get("REASONING", []),
            key=lambda x: x["confidence"],
            reverse=True,
        )[:3]

        top_decisions = sorted(
            discourse_sections.get("DECISION", []),
            key=lambda x: x["confidence"],
            reverse=True,
        )[:3]

        return {
            "document_key": document_key,
            "total_paragraphs": total_paras,
            "role_counts": role_counts,
            "role_percentages": role_percentages,
            "discourse_sections": discourse_sections,
            "paragraphs": classified_paragraphs,
            "key_reasoning_paragraphs": top_reasoning,
            "key_decision_paragraphs": top_decisions,
        }

    def filter_paragraphs_by_role(
        self,
        paragraphs: List[Dict[str, Any]],
        target_roles: List[str],
        min_confidence: float = 0.0,
    ) -> List[Dict[str, Any]]:
        """
        Filters pre-classified paragraphs by specific rhetorical roles and confidence threshold.
        """
        targets = {r.upper().strip() for r in target_roles}
        filtered = []
        for p in paragraphs:
            role = p.get("primary_role", "").upper().strip()
            conf = float(p.get("confidence", 0.0))
            if role in targets and conf >= min_confidence:
                filtered.append(p)
        return filtered

