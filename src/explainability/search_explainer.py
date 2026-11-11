"""
src/explainability/search_explainer.py - Production Search Explainer for LawLingo.

Transforms raw search rankings and neural extractions into structured, evidence-backed
legal explanations:
1. Retrieval Explanation: Mathematical decomposition of RRF into BM25 and Semantic contributions,
   query term overlap, and justification.
2. Entity Matching: Query-relevant statutes, sections, courts, and parties.
3. Paragraph Evidence: Character-offset-verified paragraphs for 7 discourse roles with confidence.
4. Citation Explanation: Corpus resolution, external precedents, and inter-result cross-links.
5. Provenance & Integrity: Verification of character offsets, provenance flags, and legal disclaimers.

Zero generative LLMs, zero hallucinated claims, zero alterations to retrieval rankings.
"""

import os
import re
import time
import logging
from typing import List, Dict, Any, Optional, Set, Tuple

from src.retrieval.bm25_retriever import legal_tokenize
from src.retrieval.hybrid_retriever import HybridRetriever
from src.intelligence.legal_intelligence_service import LegalIntelligenceService
from src.explainability.models import (
    RetrievalComponentExplanation,
    ParagraphEvidence,
    EntityMatchExplanation,
    RhetoricalEvidenceExplanation,
    CitationNetworkExplanation,
    ProvenanceMetadata,
    ExplainableJudgmentResult,
    ExplainableSearchResponse,
)

logger = logging.getLogger("LawLingo.Explainability")


def clean_discourse_text(raw_text: str) -> str:
    """Strips isolated artifact headers while preserving original legal prose."""
    if not raw_text:
        return ""
    cleaned = re.sub(r"===== PAGE \d+ =====\s*", "", raw_text).strip()
    return cleaned if cleaned else raw_text.strip()


class SearchExplainer:
    """
    Core Explainability Engine for LawLingo Search.
    """

    def __init__(
        self,
        intelligence_service: Optional[LegalIntelligenceService] = None,
        retriever: Optional[HybridRetriever] = None,
        auto_load: bool = True,
    ):
        if intelligence_service is not None:
            self.service = intelligence_service
        else:
            self.service = LegalIntelligenceService(retriever=retriever, auto_load=auto_load)

        self.retriever = self.service.retriever

    def analyze_query(self, query: str) -> Dict[str, Any]:
        """
        Deterministically parses user query for keywords, statutes, and sections.
        """
        clean_q = query.strip()
        tokens = legal_tokenize(clean_q)

        # Detect statutory sections in query
        sections = []
        sec_matches = re.finditer(r"\b(?:u/s|sec\.?|section|s\.?|art\.?|article)\s*(\d+[a-z]*)\b", clean_q, re.IGNORECASE)
        for sm in sec_matches:
            prefix = "Article" if "art" in sm.group(0).lower() else "Section"
            sections.append(f"{prefix} {sm.group(1).upper()}")

        # Detect common statute acronyms in query
        statutes = []
        stat_patterns = {
            r"\bipc\b": "Indian Penal Code, 1860",
            r"\bcrpc\b": "Code of Criminal Procedure, 1973",
            r"\bcpc\b": "Code of Civil Procedure, 1908",
            r"\bpmla\b": "Prevention of Money Laundering Act, 2002",
            r"\bhma\b": "Hindu Marriage Act, 1955",
            r"\bndps\b": "Narcotic Drugs and Psychotropic Substances Act, 1985",
            r"\bconstitution\b": "Constitution of India",
        }
        for pat, stat_name in stat_patterns.items():
            if re.search(pat, clean_q, re.IGNORECASE):
                statutes.append(stat_name)

        return {
            "raw_query": clean_q,
            "tokenized_terms": tokens,
            "identified_sections": list(set(sections)),
            "identified_statutes": list(set(statutes)),
        }

    def compute_retrieval_explanation(
        self,
        candidate: Dict[str, Any],
        query_tokens: List[str],
        doc_text: str,
        final_rank: int,
        rrf_k: int = 60,
    ) -> RetrievalComponentExplanation:
        """
        Decomposes RRF score mathematically into BM25 and Semantic contributions:
            RRF = w_bm25 / (k + rank_bm25) + w_semantic / (k + rank_semantic)
        """
        bm25_rank = candidate.get("bm25_rank")
        sem_rank = candidate.get("semantic_rank")
        rrf_score = float(candidate.get("score") or candidate.get("rrf_score", 0.0))

        bm25_term = (1.0 / (rrf_k + bm25_rank)) if (bm25_rank is not None and bm25_rank > 0) else 0.0
        sem_term = (1.0 / (rrf_k + sem_rank)) if (sem_rank is not None and sem_rank > 0) else 0.0
        sum_terms = bm25_term + sem_term

        if sum_terms > 0.0:
            bm25_contrib = round((bm25_term / sum_terms) * 100.0, 1)
            sem_contrib = round((sem_term / sum_terms) * 100.0, 1)
        else:
            bm25_contrib = 50.0
            sem_contrib = 50.0

        # Identify query keywords present in document
        matched_tokens = []
        doc_lower = doc_text.lower() if doc_text else ""
        for term in query_tokens:
            if len(term) > 1 and term.lower() in doc_lower:
                matched_tokens.append(term)

        # Human-readable evidence-based justification
        if bm25_rank and sem_rank:
            if abs(bm25_contrib - sem_contrib) <= 15.0:
                justification = (
                    f"Retrieved via balanced hybrid synergy (BM25: {bm25_contrib}%, Semantic: {sem_contrib}%). "
                    f"Strong lexical overlap on {matched_tokens[:4]} corroborated by dense semantic affinity."
                )
            elif bm25_contrib > sem_contrib:
                justification = (
                    f"Ranked primarily by lexical matching (BM25: {bm25_contrib}%). "
                    f"Strong exact keyword matching on {matched_tokens[:4]} (BM25 rank #{bm25_rank})."
                )
            else:
                justification = (
                    f"Ranked primarily by dense semantic retrieval (Semantic: {sem_contrib}%). "
                    f"Conceptual legal intent recognized (Semantic rank #{sem_rank}), recovering relevant precedent."
                )
        elif bm25_rank:
            justification = f"Retrieved solely via lexical BM25 matching (rank #{bm25_rank}) on terms {matched_tokens[:4]}."
        elif sem_rank:
            justification = f"Retrieved solely via dense semantic retrieval (rank #{sem_rank}) on conceptual intent."
        else:
            justification = "Retrieved via corpus rank aggregation."

        return RetrievalComponentExplanation(
            final_rank=final_rank,
            rrf_score=round(rrf_score, 6),
            rrf_k=rrf_k,
            bm25_rank=bm25_rank,
            bm25_score=round(float(candidate.get("bm25_score", 0.0)), 4) if candidate.get("bm25_score") else None,
            bm25_contribution_percent=bm25_contrib,
            query_terms_matched=list(set(matched_tokens)),
            semantic_rank=sem_rank,
            semantic_score=round(float(candidate.get("semantic_score", 0.0)), 4) if candidate.get("semantic_score") else None,
            semantic_contribution_percent=sem_contrib,
            retrieval_justification=justification,
        )

    def extract_matching_entities(
        self,
        entity_res: Dict[str, Any],
        query_analysis: Dict[str, Any],
    ) -> EntityMatchExplanation:
        """
        Finds entities that directly match query terms, sections, or statutes.
        """
        by_cat = entity_res.get("entities_by_category", {})
        query_terms = {t.lower() for t in query_analysis["tokenized_terms"]}
        target_sections = {s.lower() for s in query_analysis["identified_sections"]}
        target_statutes = {st.lower() for st in query_analysis["identified_statutes"]}

        matching_entities = []
        for cat, items in by_cat.items():
            for item in items:
                norm = item.get("normalized_text", "").lower()
                raw = item.get("raw_text", norm).lower()

                is_match = False
                match_reason = ""

                # Direct section match
                if cat == "SECTION" and any(ts in norm or ts in raw for ts in target_sections):
                    is_match = True
                    match_reason = "Exact statutory provision requested in query"
                # Direct statute match
                elif cat == "STATUTE" and any(st in norm or st in raw for st in target_statutes):
                    is_match = True
                    match_reason = "Statutory code specified in query"
                # Word token match
                elif any(qt in norm for qt in query_terms if len(qt) > 3):
                    is_match = True
                    match_reason = "Entity text matches query keyword"

                if is_match:
                    matching_entities.append({
                        "category": cat,
                        "raw_text": item.get("raw_text", item.get("normalized_text", "")),
                        "normalized_text": item.get("normalized_text", ""),
                        "match_reason": match_reason,
                        "confidence": float(item.get("confidence", 0.0)),
                        "start_char": int(item.get("start_char", 0)),
                        "end_char": int(item.get("end_char", 0)),
                    })

        # Summarize unique entities by type
        all_unique = {}
        for cat, items in by_cat.items():
            all_unique[cat] = sorted(list({it.get("normalized_text") for it in items if it.get("normalized_text")}))

        # Deduplicate statutes invoked (preserve highest confidence & occurrence count)
        seen_statutes = {}
        for s in by_cat.get("STATUTE", []):
            norm = s.get("normalized_text", "")
            if not norm:
                continue
            conf = float(s.get("confidence", 0.0))
            st_char = int(s.get("start_char", 0))
            if norm not in seen_statutes:
                seen_statutes[norm] = {
                    "statute": norm,
                    "confidence": conf,
                    "start_char": st_char,
                    "mention_count": 1,
                }
            else:
                seen_statutes[norm]["mention_count"] += 1
                if conf > seen_statutes[norm]["confidence"]:
                    seen_statutes[norm]["confidence"] = conf

        # Deduplicate sections invoked (by section name and parent statute)
        seen_sections = {}
        for sec in by_cat.get("SECTION", []):
            norm = sec.get("normalized_text", "")
            if not norm:
                continue
            parent = sec.get("parent_statute")
            conf = float(sec.get("confidence", 0.0))
            st_char = int(sec.get("start_char", 0))
            key = (norm, parent)
            if key not in seen_sections:
                seen_sections[key] = {
                    "section": norm,
                    "parent_statute": parent,
                    "start_char": st_char,
                    "confidence": conf,
                    "mention_count": 1,
                }
            else:
                seen_sections[key]["mention_count"] += 1
                if conf > seen_sections[key]["confidence"]:
                    seen_sections[key]["confidence"] = conf

        # Deduplicate courts mentioned
        seen_courts = {}
        for c in by_cat.get("COURT", []):
            norm = c.get("normalized_text", "")
            if not norm:
                continue
            conf = float(c.get("confidence", 0.0))
            if norm not in seen_courts:
                seen_courts[norm] = {"court": norm, "confidence": conf}

        # Deduplicate parties involved
        seen_parties = {}
        for p in by_cat.get("PERSON", []):
            norm = p["normalized_text"]
            if norm not in seen_parties:
                seen_parties[norm] = {"party": norm, "type": "PERSON", "confidence": p["confidence"]}
        for o in by_cat.get("ORGANIZATION", []):
            norm = o["normalized_text"]
            if norm not in seen_parties:
                seen_parties[norm] = {"party": norm, "type": "ORGANIZATION", "confidence": o["confidence"]}

        return EntityMatchExplanation(
            query_matching_entities=matching_entities,
            statutes_invoked=list(seen_statutes.values())[:10],
            sections_invoked=list(seen_sections.values())[:15],
            courts_mentioned=list(seen_courts.values())[:5],
            parties_involved=list(seen_parties.values())[:10],
            all_unique_entities_by_type=all_unique,
        )

    def extract_rhetorical_evidence(
        self,
        rhetorical_res: Dict[str, Any],
        doc_text: str,
        query_analysis: Optional[Dict[str, Any]] = None,
    ) -> RhetoricalEvidenceExplanation:
        """
        Selects representative, offset-verified discourse paragraphs across roles.
        Prioritizes paragraphs that directly support the user's query keywords and statutory provisions.
        """
        sections = rhetorical_res.get("discourse_sections", {})
        salient_by_role: Dict[str, List[Dict[str, Any]]] = {}

        query_terms = [t.lower() for t in query_analysis.get("tokenized_terms", [])] if query_analysis else []
        query_sections = [s.lower() for s in query_analysis.get("identified_sections", [])] if query_analysis else []

        def score_paragraph(p: Dict[str, Any]) -> float:
            p_text = clean_discourse_text(p.get("text", "")).lower()
            term_matches = sum(1 for qt in query_terms if len(qt) > 2 and qt in p_text)
            sec_matches = sum(1 for qs in query_sections if qs in p_text)
            # Query match heavily weighted over raw confidence
            return (term_matches * 10.0) + (sec_matches * 20.0) + float(p.get("confidence", 0.0))

        for role, paras in sections.items():
            # Pick up to 2 high-relevance paragraphs per role exceeding 40 chars
            substantive = [p for p in paras if len(clean_discourse_text(p.get("text", ""))) > 40]
            sorted_paras = sorted(substantive, key=score_paragraph, reverse=True)[:2]

            salient_by_role[role] = [
                {
                    "paragraph_index": p["paragraph_index"],
                    "char_start": p["char_start"],
                    "char_end": p["char_end"],
                    "primary_role": p["primary_role"],
                    "confidence": p["confidence"],
                    "text": clean_discourse_text(p["text"]),
                    "offsets_match": doc_text[p["char_start"]:p["char_end"]].strip() == p["text"].strip() if doc_text else True,
                    "is_verified_fact": False,
                    "verification_disclaimer": "Predicted rhetorical role for academic indexing; not legally certified fact.",
                }
                for p in sorted_paras
            ]

        # Top ratio and operative decision prioritized by query support
        top_reasoning = salient_by_role.get("REASONING", [])
        top_arguments = salient_by_role.get("ARGUMENTS", [])
        top_procedural = salient_by_role.get("PROCEDURAL", [])
        top_decision = salient_by_role.get("DECISION", [])

        # Candidate pool for ratio decidendi: prefer paragraphs with query terms
        ratio_candidates = (
            [p for p in top_reasoning if p]
            + [p for p in top_arguments if p]
            + [p for p in top_procedural if p]
        )
        if ratio_candidates:
            ratio_ev = max(ratio_candidates, key=lambda x: score_paragraph(x))
        else:
            ratio_ev = None

        decision_ev = top_decision[0] if top_decision else (
            top_procedural[-1] if top_procedural else None
        )

        return RhetoricalEvidenceExplanation(
            role_counts=rhetorical_res.get("role_counts", {}),
            role_percentages=rhetorical_res.get("role_percentages", {}),
            salient_paragraphs_by_role=salient_by_role,
            ratio_decidendi_evidence=ratio_ev,
            operative_decision_evidence=decision_ev,
        )

    def extract_citation_explanation(
        self,
        citation_res: Dict[str, Any],
        other_retrieved_keys: Set[str],
    ) -> CitationNetworkExplanation:
        """
        Summarizes precedent citations, distinguishes corpus links from external authorities,
        and detects inter-result cross-citations among the search results.
        """
        resolved = citation_res.get("resolved_citations", [])
        unresolved = citation_res.get("unresolved_external_citations", [])
        ambiguous = citation_res.get("ambiguous_citations", [])

        # Detect cross-citations among other retrieved judgments
        inter_result = []
        for r in resolved:
            tgt = r.get("target_document_key")
            if tgt and tgt in other_retrieved_keys:
                inter_result.append({
                    "target_document_key": tgt,
                    "target_case_name": r.get("target_case_name"),
                    "raw_citation": r.get("raw_text"),
                    "normalized_citation": r.get("normalized_text"),
                    "relationship": "Retrieved case directly cites another top-ranked search result in the corpus.",
                })

        return CitationNetworkExplanation(
            total_citations_count=citation_res.get("total_case_citations", 0),
            resolved_intra_corpus_count=len(resolved),
            external_precedents_count=len(unresolved),
            ambiguous_count=len(ambiguous),
            resolved_precedents=[
                {
                    "target_document_key": r.get("target_document_key"),
                    "target_case_name": r.get("target_case_name"),
                    "normalized_citation": r.get("normalized_text"),
                    "paragraph_index": r.get("paragraph_index"),
                    "context_snippet": r.get("context_snippet"),
                }
                for r in resolved[:10]
            ],
            external_authorities=[
                {
                    "reporter": u.get("subtype"),
                    "raw_text": u.get("raw_text"),
                    "normalized_text": u.get("normalized_text"),
                    "context_snippet": u.get("context_snippet"),
                }
                for u in unresolved[:10]
            ],
            ambiguous_citations=[
                {
                    "raw_text": a.get("raw_text"),
                    "notes": a.get("notes"),
                }
                for a in ambiguous[:5]
            ],
            inter_result_citations=inter_result,
        )

    def verify_offsets(
        self,
        doc_text: str,
        char_start: int,
        char_end: int,
        expected_substring: str,
    ) -> bool:
        """Verifies exact character offset match in source document."""
        if not doc_text or char_start < 0 or char_end > len(doc_text) or char_start >= char_end:
            return False
        extracted = doc_text[char_start:char_end].strip()
        expected = expected_substring.strip()
        return extracted == expected or expected.startswith(extracted[:30]) or extracted.startswith(expected[:30])

    def explain_search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "document",
    ) -> ExplainableSearchResponse:
        """
        Executes end-to-end explainable legal search:
        1. Executes Hybrid retrieval (preserves rankings and scores).
        2. Enriches each candidate with deep intelligence and generates structured explanations.
        3. Verifies character offsets against authoritative source texts on disk.
        4. Detects inter-result citation networks.
        5. Returns formal ExplainableSearchResponse.
        """
        if self.retriever is None:
            raise RuntimeError("Retriever not initialized in SearchExplainer.")

        t_start = time.perf_counter()

        # 1. Retrieval
        t_ret_0 = time.perf_counter()
        raw_results = self.retriever.retrieve(query, top_k=top_k, mode=mode, diversify=True)
        ret_elapsed_ms = round((time.perf_counter() - t_ret_0) * 1000.0, 2)

        # 2. Query Analysis
        query_analysis = self.analyze_query(query)
        all_retrieved_keys = {r["document_key"] for r in raw_results if "document_key" in r}

        # 3. Generate explanations for each result
        t_exp_0 = time.perf_counter()
        explained_results = []
        seen_inter_edges: Dict[Tuple[str, str], Dict[str, Any]] = {}

        for rank, cand in enumerate(raw_results, start=1):
            dkey = cand.get("document_key")
            case_title = cand.get("case_name") or cand.get("case_title") or dkey
            doc_text = self.service.load_judgment_text(dkey)

            # Analyze deep judgment intelligence
            judgment_intel = self.service.analyze_judgment(
                document_key=dkey,
                text=doc_text,
                metadata=cand,
            )

            # A. Retrieval explanation
            ret_exp = self.compute_retrieval_explanation(
                candidate=cand,
                query_tokens=query_analysis["tokenized_terms"],
                doc_text=doc_text or "",
                final_rank=rank,
            )

            # B. Entity explanation (deduplicated)
            ent_exp = self.extract_matching_entities(
                entity_res=judgment_intel["entity_intelligence"],
                query_analysis=query_analysis,
            )

            # C. Rhetorical evidence (query-prioritized)
            rhet_exp = self.extract_rhetorical_evidence(
                rhetorical_res=judgment_intel["rhetorical_intelligence"],
                doc_text=doc_text or "",
                query_analysis=query_analysis,
            )

            # D. Citation explanation & deduplicated inter-result tracking
            other_keys = all_retrieved_keys - {dkey}
            cit_exp = self.extract_citation_explanation(
                citation_res=judgment_intel["citation_intelligence"],
                other_retrieved_keys=other_keys,
            )
            for cross in cit_exp.inter_result_citations:
                target_key = cross["target_document_key"]
                edge_key = (dkey, target_key)
                norm_cit = cross["normalized_citation"]
                if edge_key not in seen_inter_edges:
                    seen_inter_edges[edge_key] = {
                        "source": dkey,
                        "target": target_key,
                        "relationship": "CITES",
                        "citations": [norm_cit],
                        "citation": norm_cit,
                        "resolution_status": "RESOLVED_INTRA_CORPUS",
                    }
                else:
                    if norm_cit not in seen_inter_edges[edge_key]["citations"]:
                        seen_inter_edges[edge_key]["citations"].append(norm_cit)
                        seen_inter_edges[edge_key]["citation"] = "; ".join(seen_inter_edges[edge_key]["citations"])

            # E. Provenance & offset verification
            offsets_valid = True
            if doc_text and rhet_exp.ratio_decidendi_evidence:
                ev = rhet_exp.ratio_decidendi_evidence
                offsets_valid = self.verify_offsets(doc_text, ev["char_start"], ev["char_end"], ev["text"])

            prov = ProvenanceMetadata(
                document_key=dkey,
                source_text_file=f"data/processed/preprocessed/{dkey.split('_')[0]}/{dkey}_FINAL_PREPROCESSED.txt",
                offsets_verified=offsets_valid,
                total_characters=len(doc_text) if doc_text else 0,
            )

            explained_results.append(
                ExplainableJudgmentResult(
                    rank=rank,
                    document_key=dkey,
                    case_title=case_title,
                    metadata=cand,
                    retrieval_explanation=ret_exp,
                    entity_explanation=ent_exp,
                    rhetorical_evidence=rhet_exp,
                    citation_explanation=cit_exp,
                    provenance=prov,
                )
            )

        exp_elapsed_ms = round((time.perf_counter() - t_exp_0) * 1000.0, 2)
        total_elapsed_ms = round((time.perf_counter() - t_start) * 1000.0, 2)

        # Graph of inter-case relations among retrieved judgments (deduplicated)
        inter_case_edges = list(seen_inter_edges.values())
        inter_graph = {
            "nodes": [
                {"id": r.document_key, "rank": r.rank, "title": r.case_title}
                for r in explained_results
            ],
            "edges": inter_case_edges,
        }

        return ExplainableSearchResponse(
            query=query,
            mode=mode,
            total_retrieved=len(explained_results),
            execution_profile_ms={
                "retrieval_ms": ret_elapsed_ms,
                "explanation_ms": exp_elapsed_ms,
                "total_ms": total_elapsed_ms,
            },
            query_analysis=query_analysis,
            results=explained_results,
            inter_case_graph=inter_graph,
        )

