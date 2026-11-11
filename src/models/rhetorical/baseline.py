"""
LawLingo Rhetorical Role Classification Baseline Model.

Implements a deterministic position- and structural-keyword-based heuristic classifier
to serve as the comparative baseline against InLegalBERT.
"""

import re
from typing import List, Dict, Any
from src.models.rhetorical.metrics import CANONICAL_ROLES, compute_sequence_metrics


class PositionHeuristicRhetoricalBaseline:
    """
    Deterministic rule-based baseline combining paragraph position and domain discourse markers
    to classify paragraphs into one of the 7 canonical rhetorical roles.
    """
    def __init__(self):
        pass

    def predict_role(self, text: str, position: int = -1) -> str:
        text_lower = text.lower().strip()

        # 1. DECISION patterns
        if text.startswith("Held:") or "in the result, the appeal" in text_lower or \
           "appeal is accordingly allowed" in text_lower or "appeal is dismissed" in text_lower or \
           "conviction is set aside" in text_lower or "judgment of the high court is set aside" in text_lower or \
           "bail is granted" in text_lower or "no order as to costs" in text_lower:
            return "DECISION"

        # 2. PROCEDURAL patterns
        if "case details" in text_lower or "civil appellate jurisdiction" in text_lower or \
           "criminal appellate jurisdiction" in text_lower or "appearances:" in text_lower or \
           "list of citations and other references" in text_lower or \
           (position == 0 and ("jj.]" in text_lower or "c.j.i.]" in text_lower or "leave granted" in text_lower)):
            return "PROCEDURAL"

        # 3. ISSUES patterns
        if "issue for consideration:" in text_lower or "points for determination" in text_lower or \
           "the question that arises for consideration" in text_lower or "the questions framed" in text_lower or \
           "whether the high court was justified" in text_lower:
            return "ISSUES"

        # 4. ARGUMENTS patterns
        if "learned senior counsel argued" in text_lower or "counsel appearing for the appellant" in text_lower or \
           "it was contended by the" in text_lower or "vehemently argued that" in text_lower or \
           "learned asg submitted that" in text_lower or "on behalf of the state, it was urged" in text_lower:
            return "ARGUMENTS"

        # 5. EVIDENCE patterns
        if re.search(r"\b(?:pw-\d+|dw-\d+|deposition|post-mortem report|exhibit p-\d+|attesting witness|fsl report)\b", text_lower):
            return "EVIDENCE"

        # 6. Fallback based on structural position
        if position in [0, 1]:
            return "FACTS"
        elif position in [2, 3]:
            return "REASONING"
        elif position == 4:
            return "DECISION"

        # General default
        return "REASONING"

    def predict_batch(self, texts: List[str], positions: List[int]) -> List[str]:
        return [self.predict_role(t, p) for t, p in zip(texts, positions)]

    def evaluate_batch(
        self, texts: List[str], positions: List[int], gold_roles: List[str]
    ) -> Dict[str, Any]:
        preds = self.predict_batch(texts, positions)
        return compute_sequence_metrics(preds, gold_roles, classes=CANONICAL_ROLES)

