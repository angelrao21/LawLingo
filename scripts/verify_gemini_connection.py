"""
verify_gemini_connection.py - Verify live Gemini API connectivity for LawLingo Phase 4.
Reads GEMINI_API_KEY from environment or .env (never prints or logs the key).
"""

import os
import sys

sys.path.insert(0, os.path.abspath("."))
from src.llm.client import LLMClient, LLMProviderConfig


def main():
    key = LLMProviderConfig.get_api_key("gemini")
    if not key:
        print("BLOCKER: GEMINI_API_KEY is not configured (or still a placeholder) in .env / environment.")
        print("Please add your Google AI Studio key to .env as: GEMINI_API_KEY=AIza...")
        sys.exit(1)

    client = LLMClient(provider="gemini")
    resp = client.generate(
        system_prompt="You are a concise assistant.",
        user_prompt="Reply with exactly: GEMINI_LIVE_OK",
        temperature=0.0,
        max_tokens=20,
    )
    if resp.success:
        print(f"SUCCESS: Connected to Gemini ({resp.model}) in {resp.latency_ms:.1f}ms | Tokens: {resp.usage.total_tokens}")
        print(f"Response: {resp.content.strip()}")
    else:
        print(f"FAILED: {resp.error}")
        sys.exit(2)


if __name__ == "__main__":
    main()
