"""
app/services.py - Shared Backend Services, Caching, and Async LLM Job Manager for LawLingo.
"""

import json
import logging
import os
import threading
import time
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Optional

import pandas as pd
import spacy

from src.explainability.search_explainer import SearchExplainer
from src.intelligence.legal_intelligence_service import LegalIntelligenceService
from src.llm import LLMProviderConfig, LLMSearchPipeline
from src.retrieval.entity_rr_hybrid_retriever import EntityRhetoricalHybridRetriever
from src.retrieval.lexical_baselines import LexicalBaselineRetriever
from src.retrieval.supervised_reranker import SupervisedPrecedentReranker

logger = logging.getLogger("LawLingo.Services")


class TTLCache:
    """Thread-safe bounded LRU/TTL cache for deterministic NLP responses."""

    def __init__(self, max_size: int = 128, ttl_seconds: int = 600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self._store: OrderedDict[str, tuple[float, Any]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: str) -> Optional[Any]:
        now = time.time()
        with self._lock:
            item = self._store.get(key)
            if item is None:
                return None
            ts, val = item
            if now - ts > self.ttl_seconds:
                del self._store[key]
                return None
            self._store.move_to_end(key)
            return val

    def set(self, key: str, val: Any) -> None:
        now = time.time()
        with self._lock:
            self._store[key] = (now, val)
            self._store.move_to_end(key)
            while len(self._store) > self.max_size:
                self._store.popitem(last=False)


class BackendEngine:
    """Singleton container for all LawLingo models, retrievers, caches, and async LLM jobs."""

    def __init__(self):
        self.explainer: Optional[SearchExplainer] = None
        self.intelligence_service: Optional[LegalIntelligenceService] = None
        self.llm_pipeline: Optional[LLMSearchPipeline] = None
        self.rr_entity_retriever: Optional[EntityRhetoricalHybridRetriever] = None
        self.supervised_reranker: Optional[SupervisedPrecedentReranker] = None
        self._bow_retriever: Optional[LexicalBaselineRetriever] = None
        self._tfidf_retriever: Optional[LexicalBaselineRetriever] = None
        self._lexical_lock = threading.Lock()
        self._spacy_nlp = None
        self._source_lookup_df: Optional[pd.DataFrame] = None

        self.cache = TTLCache(max_size=128, ttl_seconds=600)
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="llm-job")
        self.jobs: Dict[str, Dict[str, Any]] = {}
        self._jobs_lock = threading.Lock()
        self.llm_history_path = "data/reports/llm_execution_history.jsonl"

        self.initialized = False
        self.init_error: Optional[str] = None

    def initialize(self) -> None:
        t0 = time.perf_counter()
        try:
            self.explainer = SearchExplainer(auto_load=True)
            self.intelligence_service = self.explainer.service
            self.llm_pipeline = LLMSearchPipeline(retriever=self.explainer.retriever)

            rr_service = self.intelligence_service.pipeline.rhetorical_service
            self.rr_entity_retriever = EntityRhetoricalHybridRetriever(
                hybrid_retriever=self.explainer.retriever,
                rhetorical_service=rr_service,
            )

            reranker_path = (
                "models/reranker/phase10_reranker_v2.pkl"
                if os.path.exists("models/reranker/phase10_reranker_v2.pkl")
                else "models/reranker/precedent_logreg_reranker.pkl"
            )
            if os.path.exists(reranker_path):
                self.supervised_reranker = SupervisedPrecedentReranker.load(
                    reranker_path,
                    hybrid_retriever=self.explainer.retriever,
                    rhetorical_service=rr_service,
                )

            try:
                self._spacy_nlp = spacy.load("en_core_web_sm")
            except Exception as e:
                logger.warning(f"Could not load spaCy en_core_web_sm: {e}")

            lookup_path = "data/processed/source_lookup.parquet"
            if os.path.exists(lookup_path):
                self._source_lookup_df = pd.read_parquet(lookup_path)

            self.initialized = True
            logger.info(f"BackendEngine initialized in {time.perf_counter() - t0:.2f}s.")
        except Exception as e:
            self.init_error = str(e)
            logger.error(f"BackendEngine initialization failed: {e}", exc_info=True)

    def get_lexical_retriever(self, mode: str) -> LexicalBaselineRetriever:
        with self._lexical_lock:
            if mode == "bow":
                if self._bow_retriever is None:
                    self._bow_retriever = LexicalBaselineRetriever.load_from_catalog(mode="bow")
                return self._bow_retriever
            if mode == "tfidf":
                if self._tfidf_retriever is None:
                    self._tfidf_retriever = LexicalBaselineRetriever.load_from_catalog(mode="tfidf")
                return self._tfidf_retriever
        raise ValueError(f"Unsupported lexical mode: {mode}")

    def get_spacy(self):
        if self._spacy_nlp is None:
            self._spacy_nlp = spacy.load("en_core_web_sm")
        return self._spacy_nlp

    def get_source_lookup(self) -> pd.DataFrame:
        if self._source_lookup_df is None:
            self._source_lookup_df = pd.read_parquet("data/processed/source_lookup.parquet")
        return self._source_lookup_df

    @staticmethod
    def classify_llm_execution_mode(result: Dict[str, Any]) -> str:
        """
        Distinguish fully live LLM results from partial or offline fallback results.
        """
        if not result.get("is_fallback"):
            return "live_llm"
        tokens = int(result.get("telemetry", {}).get("token_usage", {}).get("total_tokens", 0) or 0)
        if tokens > 0:
            return "partial_live_with_fallback"
        return "offline_fallback"

    def record_llm_execution(self, query: str, result: Dict[str, Any]) -> None:
        mode = self.classify_llm_execution_mode(result)
        result["execution_mode"] = mode
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "query": query[:200],
            "execution_mode": mode,
            "is_fallback": bool(result.get("is_fallback")),
            "provider": result.get("provider"),
            "model": result.get("model"),
            "total_tokens": int(result.get("telemetry", {}).get("token_usage", {}).get("total_tokens", 0) or 0),
            "total_latency_ms": result.get("telemetry", {}).get("total_latency_ms"),
            "fallback_reason": result.get("fallback_reason"),
        }
        try:
            os.makedirs(os.path.dirname(self.llm_history_path), exist_ok=True)
            with open(self.llm_history_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
        except Exception as e:
            logger.warning(f"Failed to log LLM execution history: {e}")

    def submit_llm_job(
        self,
        query: str,
        top_k: int = 5,
        query_date: Optional[str] = None,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        force_fallback: bool = False,
        timeout_seconds: int = 60,
    ) -> str:
        job_id = str(uuid.uuid4())
        with self._jobs_lock:
            self.jobs[job_id] = {
                "job_id": job_id,
                "status": "queued",
                "progress_pct": 10,
                "stage": "queued",
                "query": query,
                "created_at": time.time(),
                "result": None,
                "error": None,
            }

        def _run():
            try:
                with self._jobs_lock:
                    self.jobs[job_id].update({"status": "running", "progress_pct": 30, "stage": "3stage_llm_retrieval"})

                t0 = time.perf_counter()
                res = self.llm_pipeline.retrieve_precedents(
                    query=query,
                    top_k=top_k,
                    query_date=query_date,
                    provider=provider,
                    model=model,
                    force_fallback=force_fallback,
                )
                elapsed = time.perf_counter() - t0
                if elapsed > timeout_seconds:
                    res["timeout_warning"] = f"Job exceeded soft timeout ({elapsed:.1f}s > {timeout_seconds}s)."

                self.record_llm_execution(query, res)
                with self._jobs_lock:
                    self.jobs[job_id].update({
                        "status": "completed",
                        "progress_pct": 100,
                        "stage": "completed",
                        "execution_mode": res.get("execution_mode"),
                        "result": res,
                    })
            except Exception as e:
                logger.error(f"Async LLM job {job_id} failed: {e}", exc_info=True)
                with self._jobs_lock:
                    self.jobs[job_id].update({
                        "status": "failed",
                        "progress_pct": 100,
                        "stage": "failed",
                        "error": str(e),
                    })

        self.executor.submit(_run)
        return job_id

    def get_llm_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._jobs_lock:
            return self.jobs.get(job_id)


engine = BackendEngine()
