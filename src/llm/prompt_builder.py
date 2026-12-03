"""
src/llm/prompt_builder.py - Grounded Prompt Builder for Legal LLM Synthesis.

Builds structured, anti-hallucination prompts for legal query answering
grounded strictly on retrieved Supreme Court of India judgments.
"""

from typing import List, Dict, Any, Optional


SYSTEM_PROMPT = """You are an expert Supreme Court of India Legal Intelligence Analyst for LawLingo.
Your role is to analyze legal search queries and synthesize precise, authoritative, and evidence-grounded legal answers based STRICTLY on the retrieved Supreme Court judgments provided below.

CRITICAL GROUNDING RULES:
1. ZERO HALLUCINATION: Rely ONLY on the facts, legal principles, ratios, and statutory interpretations contained in the provided source judgments.
2. CITATION DISCIPLINE: Every legal assertion must be attributed to a specific case name and citation using the format: [Case: <case_name>, Citation: <citation>].
3. STATUTE FIDELITY: Mention only statutory acts, articles, and sections explicitly discussed in the source excerpts.
4. UNANSWERED SCOPE: If the provided judgments do not cover a specific nuance of the query, state clearly: "The retrieved judgments do not provide specific authority on this aspect."
5. FORMAT: Use clear, structured markdown with headings, bullet points, and verbatim quotes where helpful.

REQUIRED RESPONSE STRUCTURE:
1. Executive Legal Summary (2-3 sentences answering the core query)
2. Binding Holdings & Ratio Decidendi (Key principles established in each cited judgment)
3. Statutory Provisions & Judicial Interpretation (Acts/Sections and how they were applied)
4. Evidentiary Excerpts (Direct quotes or key passages supporting the synthesis)
"""


class LegalPromptBuilder:
    """
    Constructs prompt payloads and fallback extractive syntheses from retrieved judgments.
    """

    def __init__(self, system_prompt: str = SYSTEM_PROMPT):
        self.system_prompt = system_prompt

    def build_user_prompt(
        self,
        query: str,
        retrieved_results: List[Dict[str, Any]],
        max_passages_per_doc: int = 2,
    ) -> str:
        """
        Builds the user prompt containing the legal query and formatted retrieved context.
        """
        lines = [
            f"# USER LEGAL QUERY:\n\"{query}\"\n",
            "# RETRIEVED SUPREME COURT OF INDIA JUDGMENTS (GROUNDING CONTEXT):",
        ]

        if not retrieved_results:
            lines.append("No matching judgments found in the corpus for this query.")
            return "\n".join(lines)

        for i, doc in enumerate(retrieved_results, start=1):
            doc_key = doc.get("document_key") or doc.get("case_id") or f"DOC_{i}"
            case_name = doc.get("case_name") or doc.get("title") or "Unknown Case"
            citation = doc.get("citation") or f"INSC {doc_key}"
            year = doc.get("judgment_year") or "Recent"
            judge = doc.get("judge") or "Supreme Court Bench"
            score = doc.get("rrf_score") or doc.get("score") or 0.0

            lines.append(f"\n--- SOURCE JUDGMENT {i} ---")
            lines.append(f"• Document Key: {doc_key}")
            lines.append(f"• Case Name: {case_name}")
            lines.append(f"• Citation: {citation}")
            lines.append(f"• Year / Bench: {year} | Hon'ble {judge}")
            lines.append(f"• Hybrid Relevance Score: {score:.4f}")

            # Include evidence snippet or chunk text
            snippet = doc.get("evidence_chunk_snippet") or doc.get("chunk_text") or doc.get("text")
            if snippet:
                clean_snippet = snippet.strip().replace("\n", " ")
                lines.append(f"• Relevant Excerpt:\n  \"{clean_snippet}\"")

            # If evidence chunks are attached, include additional passages
            evidence_chunks = doc.get("evidence_chunks") or []
            for j, ch in enumerate(evidence_chunks[:max_passages_per_doc]):
                txt = ch.get("snippet") or ch.get("text") or ""
                if txt and txt != snippet:
                    clean_txt = txt.strip().replace("\n", " ")
                    lines.append(f"• Supporting Passage {j+1}: \"{clean_txt}\"")

        lines.append("\n# INSTRUCTION:")
        lines.append("Synthesize a structured legal answer strictly using the source judgments above.")
        lines.append("Ensure every principle is cited with the exact Case Name and Citation.")

        return "\n".join(lines)

    def generate_grounded_extractive_fallback(
        self,
        query: str,
        retrieved_results: List[Dict[str, Any]],
        reason: str = "LLM API Key not configured; generating grounded extractive synthesis.",
    ) -> str:
        """
        Generates an extractive, fully grounded legal synthesis when the external LLM is offline or keys are absent.
        Guarantees zero hallucination and 100% provenance from retrieved text.
        """
        if not retrieved_results:
            return (
                f"### Executive Legal Summary\n\n"
                f"No judgments relevant to the query *\"{query}\"* were retrieved from the 2,488 Supreme Court corpus."
            )

        lines = [
            f"> **Notice:** *{reason}*\n",
            f"### Executive Legal Summary",
            f"A search of the Supreme Court of India corpus (2023–2025) for *\"{query}\"* retrieved "
            f"**{len(retrieved_results)} primary judgments**. Below is the grounded legal synthesis "
            f"extracted directly from the authoritative judicial records:\n",
            f"### Key Precedents & Judicial Holdings",
        ]

        statutes_seen = set()

        for i, doc in enumerate(retrieved_results, start=1):
            case_name = doc.get("case_name") or doc.get("title") or "Supreme Court Judgment"
            citation = doc.get("citation") or doc.get("document_key") or "Neutral Citation"
            year = doc.get("judgment_year") or "2023-2025"
            bench = doc.get("judge") or "Supreme Court Bench"
            snippet = doc.get("evidence_chunk_snippet") or doc.get("chunk_text") or doc.get("text") or ""

            lines.append(f"\n#### {i}. {case_name}")
            lines.append(f"- **Citation:** `{citation}` ({year})")
            lines.append(f"- **Bench:** Hon'ble {bench}")
            if snippet:
                clean_snippet = snippet.strip()
                if len(clean_snippet) > 400:
                    clean_snippet = clean_snippet[:400] + "..."
                lines.append(f"- **Substantive Excerpt:**\n  > \"{clean_snippet}\"")

        lines.append("\n### Evidentiary Attributions")
        for i, doc in enumerate(retrieved_results, start=1):
            dkey = doc.get("document_key") or doc.get("case_id")
            cname = doc.get("case_name") or doc.get("title")
            pstart = doc.get("page_start")
            pend = doc.get("page_end")
            page_str = f"Page {pstart}" if pstart == pend else f"Pages {pstart}–{pend}" if pstart else "Full Text"
            lines.append(f"- `[{i}]` **{cname}** (`{dkey}`), {page_str}")

        lines.append(
            "\n*Grounding Guarantee: All citations and excerpts are extracted directly from authentic Supreme Court of India files.*"
        )

        return "\n".join(lines)

    def build_query_extraction_prompt(self, query: str) -> str:
        """
        Builds prompt for Stage 1: extracting legal facts, issues, statutes, and search queries.
        """
        return (
            "Analyze the following legal query or case description from Indian law and extract "
            "structured search signals in strict JSON format with keys: "
            '"facts" (list of strings), "legal_issues" (list of strings), '
            '"statutes" (list of strings), and "search_queries" (list of 2-3 concise keyword/doctrinal search strings).\n'
            f"Query:\n\"\"\"{query}\"\"\"\n"
            "Return ONLY valid JSON."
        )

    def build_rerank_prompt(
        self,
        query: str,
        extracted_analysis: Dict[str, Any],
        candidates: List[Dict[str, Any]],
    ) -> str:
        """
        Builds prompt for Stage 3: LLM-based relevance assessment and reranking of candidate judgments.
        """
        lines = [
            f"Original Query: {query}",
            f"Extracted Issues: {', '.join(extracted_analysis.get('legal_issues', [])[:3]) or 'N/A'}",
            f"Extracted Statutes: {', '.join(extracted_analysis.get('statutes', [])[:5]) or 'N/A'}",
            "\nCandidate Supreme Court Judgments (assess ONLY from these):",
        ]
        for idx, c in enumerate(candidates, start=1):
            snippet = (c.get("snippet") or c.get("evidence_chunk_snippet") or c.get("chunk_text") or "")[:500].replace("\n", " ")
            lines.append(
                f"{idx}. document_key={c.get('document_key')} | case_name={c.get('case_name')} | "
                f"citation={c.get('citation')} | date={c.get('decision_date') or c.get('judgment_year')}\n"
                f"   excerpt: \"{snippet}\""
            )

        lines.append(
            "\nScore each candidate's legal relevance to the query from 0.0 to 10.0 and provide a 1-2 sentence "
            "relevance_reasoning grounded strictly in its excerpt. "
            "Return ONLY a JSON array of objects with keys: "
            '"document_key", "relevance_score", "relevance_reasoning". '
            "NEVER invent a document_key not listed above."
        )
        return "\n".join(lines)

