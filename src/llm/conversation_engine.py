"""
src/llm/conversation_engine.py - Grounded Conversational Legal AI Layer.

Provides:
1. Query-intent detection across 7 legal research intents:
   - precedent_retrieval
   - judgment_summarization
   - legal_concept_explanation
   - case_comparison
   - document_analysis
   - citation_exploration
   - follow_up_clarification
2. Thread-safe session isolation (history, active_cases, active_document).
3. Three intelligence modes ('smart', 'nlp', 'llm') plus 'compare' mode,
   reusing existing NLP & Gemini pipelines without compromising independent benchmarking.
"""

import re
import threading
import time
from typing import Any, Dict, List, Optional

INTENTS = (
    "precedent_retrieval",
    "judgment_summarization",
    "legal_concept_explanation",
    "case_comparison",
    "document_analysis",
    "citation_exploration",
    "follow_up_clarification",
)


def detect_query_intent(query: str, has_context: bool = False, has_uploaded_doc: bool = False) -> str:
    q = (query or "").strip().lower()
    if any(k in q for k in ("citation", "cite", "network", "graph", "relied upon", "precedent chain", "उद्धरण", "citas")):
        return "citation_exploration"
    if any(k in q for k in ("compare", "comparison", "difference", "versus", " vs ", "both cases", "तुलना", "comparar")):
        return "case_comparison"
    if any(k in q for k in ("summarize", "summary", "tldr", "gist", "briefly", "सारांश", "resumen")):
        return "judgment_summarization"
    if any(k in q for k in ("analyze", "entities", "rhetorical", "ner", "uploaded pdf", "this document", "विश्लेषण", "analizar")) and (
        has_uploaded_doc or "document" in q or "pdf" in q or "text" in q
    ):
        return "document_analysis"
    if has_context and any(
        k in q
        for k in (
            "explain",
            "clarify",
            "why",
            "first case",
            "second case",
            "that case",
            "this judgment",
            "above",
            "more detail",
            "follow up",
            "what did it hold",
            "समझाएं",
            "explicar",
        )
    ):
        return "follow_up_clarification"
    if any(k in q for k in ("what is ", "meaning of ", "doctrine of ", "define ", "explain section", "explain article", "क्या है", "qué es")):
        return "legal_concept_explanation"
    return "precedent_retrieval"


class SessionStore:
    """Thread-safe session-isolated conversation memory."""

    def __init__(self, max_sessions: int = 200):
        self._lock = threading.Lock()
        self._sessions: Dict[str, Dict[str, Any]] = {}
        self._max_sessions = max_sessions

    def get_or_create(self, session_id: str) -> Dict[str, Any]:
        with self._lock:
            if session_id not in self._sessions:
                if len(self._sessions) >= self._max_sessions:
                    oldest_key = next(iter(self._sessions))
                    del self._sessions[oldest_key]
                self._sessions[session_id] = {
                    "session_id": session_id,
                    "created_at": time.time(),
                    "history": [],
                    "active_cases": [],
                    "active_document": None,
                }
            return self._sessions[session_id]

    def append_turn(
        self,
        session_id: str,
        user_msg: str,
        assistant_msg: str,
        intent: str,
        mode: str,
        case_keys: Optional[List[str]] = None,
    ) -> None:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is None:
                return
            sess["history"].append(
                {
                    "user": user_msg,
                    "assistant": assistant_msg,
                    "intent": intent,
                    "mode": mode,
                    "timestamp": time.time(),
                }
            )
            sess["history"] = sess["history"][-20:]
            if case_keys:
                merged = list(dict.fromkeys(case_keys + sess["active_cases"]))
                sess["active_cases"] = merged[:10]

    def set_document(self, session_id: str, doc_summary: Dict[str, Any]) -> None:
        with self._lock:
            sess = self._sessions.get(session_id)
            if sess is not None:
                sess["active_document"] = doc_summary

    def reset(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)


session_store = SessionStore()
