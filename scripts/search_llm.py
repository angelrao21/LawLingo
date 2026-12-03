"""
scripts/search_llm.py - Command-Line Interface for LLM-Based Legal Search in LawLingo.

Executes hybrid retrieval over 2,488 Supreme Court judgments, constructs an
anti-hallucination prompt, queries the configured LLM provider, and outputs
structured, evidence-backed legal answers.

Usage:
    python scripts/search_llm.py --query "anticipatory bail and personal liberty" --top-k 3
    python scripts/search_llm.py --query "Section 482 quashing commercial disputes" --provider gemini
    python scripts/search_llm.py --query "twin conditions under Section 45 PMLA" --force-fallback
    python scripts/search_llm.py --status
"""

import os
import sys
import json
import argparse
from typing import Dict, Any

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.llm.client import LLMProviderConfig
from src.llm.pipeline import LLMSearchPipeline


def print_status():
    """Displays active LLM providers and environment configurations."""
    print("=" * 70)
    print("LAWLINGO LLM PIPELINE STATUS & ENVIRONMENT DETECTION")
    print("=" * 70)
    detected = LLMProviderConfig.detect_available_providers()
    default_provider = LLMProviderConfig.get_default_provider()

    print(f"Default Active Provider:  {default_provider.upper()}")
    print("-" * 70)
    for prov, available in detected.items():
        status_str = "CONFIGURED (Key Present)" if available else "NOT CONFIGURED (Key Missing)"
        default_model = LLMProviderConfig.DEFAULT_MODELS.get(prov, "N/A")
        print(f"  • {prov.upper():<12} : {status_str:<28} [Default Model: {default_model}]")
    print("=" * 70)
    print("Environment Variables Supported:")
    print("  - GEMINI_API_KEY / GOOGLE_API_KEY (for Google Gemini)")
    print("  - OPENAI_API_KEY                  (for OpenAI GPT models)")
    print("  - GROQ_API_KEY                    (for Groq LLaMA models)")
    print("  - ANTHROPIC_API_KEY               (for Anthropic Claude models)")
    print("  - LLM_BASE_URL                    (for Local Ollama / vLLM)")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser(
        description="LawLingo LLM-Based Legal Search CLI",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--query", "-q", type=str, help="Legal query to search and synthesize")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of judgments to retrieve (default: 5)")
    parser.add_argument("--mode", type=str, default="document", choices=["document", "chunk"], help="Retrieval mode")
    parser.add_argument("--provider", "-p", type=str, default=None, choices=["gemini", "openai", "groq", "anthropic", "custom"], help="Override LLM provider")
    parser.add_argument("--model", "-m", type=str, default=None, help="Override LLM model name")
    parser.add_argument("--temperature", "-t", type=float, default=0.1, help="Sampling temperature (default: 0.1)")
    parser.add_argument("--force-fallback", action="store_true", help="Force grounded extractive fallback without API call")
    parser.add_argument("--status", action="store_true", help="Display provider configuration status and exit")
    parser.add_argument("--json", action="store_true", help="Output raw JSON response")

    args = parser.parse_args()

    if args.status:
        print_status()
        return

    if not args.query:
        print("Error: --query is required unless --status is specified.", file=sys.stderr)
        parser.print_help()
        sys.exit(1)

    print("\n" + "=" * 75)
    print("LAWLINGO — LLM-BASED LEGAL SEARCH & SYNTHESIS")
    print("=" * 75)
    print(f"Query:       \"{args.query}\"")
    print(f"Top-K:       {args.top_k}")
    print(f"Provider:    {args.provider or LLMProviderConfig.get_default_provider()}")
    print(f"Mode:        {args.mode}")
    print("-" * 75)
    print("Running hybrid retrieval over 2,488 Supreme Court judgments...")

    pipeline = LLMSearchPipeline(auto_load=True)
    res = pipeline.search_and_answer(
        query=args.query,
        top_k=args.top_k,
        mode=args.mode,
        provider=args.provider,
        model=args.model,
        temperature=args.temperature,
        force_fallback=args.force_fallback,
    )

    if args.json:
        print(json.dumps(res, indent=2))
        return

    telemetry = res["telemetry"]
    print(f"\n[RETRIEVAL COMPLETE] Retrieved {res['total_retrieved']} judgments in {telemetry['retrieval_latency_ms']} ms.")
    print(f"[LLM SYNTHESIS COMPLETE] Provider: {res['provider']} | Latency: {telemetry['llm_latency_ms']} ms | Total: {telemetry['total_latency_ms']} ms")
    if res["is_fallback"]:
        print(f"ℹ️ Notice: {res['status_message']}")

    print("\n" + "=" * 75)
    print("LEGAL SYNTHESIS & JUDICIAL HOLDINGS")
    print("=" * 75)
    print(res["llm_answer"])
    print("\n" + "=" * 75)
    print("RETRIEVED SUPREME COURT PRECEDENTS")
    print("=" * 75)

    for doc in res["retrieved_judgments"]:
        print(f"#{doc['rank']} | {doc['case_name']}")
        print(f"   Citation: {doc['citation']} | Year: {doc['year']} | Bench: Hon'ble {doc['bench']}")
        print(f"   RRF Score: {doc['rrf_score']} (BM25: #{doc['bm25_rank']}, Semantic: #{doc['semantic_rank']})")
        print(f"   Pages: {doc['page_range']} | Key: {doc['document_key']}")
        print()


if __name__ == "__main__":
    main()

