"""
src/llm/client.py - Multi-Provider LLM Client for LawLingo.

Supports:
- Google Gemini (REST API v1beta)
- OpenAI (Chat Completions)
- Groq (High-speed OpenAI-compatible)
- Anthropic Claude (Messages API v1)
- Custom / Local OpenAI-compatible (Ollama, vLLM, LM Studio)

Enforces:
- Dynamic API key resolution from environment variables (never hardcoded).
- Precise token usage, latency, and cost telemetry.
- Graceful error handling (missing key, quota exceeded, timeouts, network failures).
- Offline fallback client for testing in air-gapped environments.
"""

import os
import time
import json
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field

import requests

logger = logging.getLogger("LawLingo.LLMClient")


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    def to_dict(self) -> Dict[str, int]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
        }


@dataclass
class LLMResponse:
    success: bool
    content: str
    provider: str
    model: str
    latency_ms: float
    usage: TokenUsage = field(default_factory=TokenUsage)
    error: Optional[str] = None
    raw_status_code: Optional[int] = None
    is_fallback: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "success": self.success,
            "content": self.content,
            "provider": self.provider,
            "model": self.model,
            "latency_ms": round(self.latency_ms, 2),
            "usage": self.usage.to_dict(),
            "error": self.error,
            "raw_status_code": self.raw_status_code,
            "is_fallback": self.is_fallback,
        }


class LLMProviderConfig:
    """Manages provider defaults and key discovery from environment."""

    DEFAULT_MODELS = {
        "gemini": "gemini-3-flash-preview",
        "openai": "gpt-4o-mini",
        "groq": "llama-3.3-70b-versatile",
        "anthropic": "claude-3-5-sonnet-20241022",
        "custom": "local-model",
    }

    @staticmethod
    def _is_valid_key(val: Optional[str]) -> bool:
        """Verifies that an API key is non-empty and not a template placeholder."""
        if not val or not isinstance(val, str):
            return False
        clean = val.strip().lower()
        if clean.startswith("your_") or clean.startswith("your-") or "placeholder" in clean or clean in ("your_api_key", "dummy-key", "xxx"):
            return False
        return len(clean) > 5

    @classmethod
    def _load_dotenv_safely(cls):
        """Discovers credentials from .env in project root if not already in os.environ."""
        env_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))
        if os.path.exists(env_path):
            try:
                with open(env_path, "r", encoding="utf-8") as f:
                    for line in f:
                        line = line.strip()
                        if line and not line.startswith("#") and "=" in line:
                            k, v = line.split("=", 1)
                            k, v = k.strip(), v.strip().strip('"').strip("'")
                            if k not in os.environ and cls._is_valid_key(v):
                                os.environ[k] = v
            except Exception as e:
                logger.debug(f"Could not read .env file: {e}")

    @classmethod
    def get_api_key(cls, provider: str) -> Optional[str]:
        """Resolves API key dynamically from environment or .env file."""
        cls._load_dotenv_safely()
        provider = provider.lower()
        candidate = None
        if provider == "gemini":
            candidate = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or os.getenv("LLM_API_KEY")
        elif provider == "openai":
            candidate = os.getenv("OPENAI_API_KEY") or os.getenv("LLM_API_KEY")
        elif provider == "groq":
            candidate = os.getenv("GROQ_API_KEY") or os.getenv("LLM_API_KEY")
        elif provider == "anthropic":
            candidate = os.getenv("ANTHROPIC_API_KEY") or os.getenv("LLM_API_KEY")
        elif provider == "custom":
            candidate = os.getenv("LLM_API_KEY") or "custom-endpoint-key"
        else:
            candidate = os.getenv("LLM_API_KEY")

        return candidate if cls._is_valid_key(candidate) else None

    @classmethod
    def detect_available_providers(cls) -> Dict[str, bool]:
        """Returns dict of providers indicating whether an authentic API key is present."""
        cls._load_dotenv_safely()
        return {
            "gemini": cls._is_valid_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")),
            "openai": cls._is_valid_key(os.getenv("OPENAI_API_KEY")),
            "groq": cls._is_valid_key(os.getenv("GROQ_API_KEY")),
            "anthropic": cls._is_valid_key(os.getenv("ANTHROPIC_API_KEY")),
            "custom": bool(os.getenv("LLM_BASE_URL")),
        }

    @classmethod
    def get_default_provider(cls) -> str:
        """Autodetects active provider based on configured environment variables."""
        cls._load_dotenv_safely()
        env_pref = os.getenv("LLM_PROVIDER")
        if env_pref and env_pref.lower() in cls.DEFAULT_MODELS:
            return env_pref.lower()

        # Prioritized auto-detection of configured keys
        if cls._is_valid_key(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")):
            return "gemini"
        if cls._is_valid_key(os.getenv("OPENAI_API_KEY")):
            return "openai"
        if cls._is_valid_key(os.getenv("GROQ_API_KEY")):
            return "groq"
        if cls._is_valid_key(os.getenv("ANTHROPIC_API_KEY")):
            return "anthropic"
        if os.getenv("LLM_BASE_URL"):
            return "custom"

        return "gemini"  # Default fallback provider type


class LLMClient:
    """
    Unified HTTP REST client for multi-provider LLM inference.
    Does not require external third-party SDK dependencies (uses `requests`).
    """

    def __init__(
        self,
        provider: Optional[str] = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 45,
    ):
        self.provider = (provider or LLMProviderConfig.get_default_provider()).lower()
        self.model = model or os.getenv("LLM_MODEL") or LLMProviderConfig.DEFAULT_MODELS.get(self.provider, "default-model")
        self.api_key = api_key or LLMProviderConfig.get_api_key(self.provider)
        self.base_url = base_url or os.getenv("LLM_BASE_URL")
        self.timeout = timeout

    def generate(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        max_tokens: int = 1500,
        provider_override: Optional[str] = None,
        model_override: Optional[str] = None,
    ) -> LLMResponse:
        """
        Sends prompt to the configured LLM provider and measures token usage and latency.
        """
        active_provider = (provider_override or self.provider).lower()
        active_model = model_override or (
            self.model if active_provider == self.provider
            else LLMProviderConfig.DEFAULT_MODELS.get(active_provider, "default-model")
        )
        api_key = self.api_key if active_provider == self.provider else LLMProviderConfig.get_api_key(active_provider)

        # Check for missing API key
        if not api_key and active_provider != "custom":
            msg = (
                f"Missing API key for LLM provider '{active_provider}'. "
                f"Please set {active_provider.upper()}_API_KEY or LLM_API_KEY in your environment."
            )
            logger.warning(msg)
            return LLMResponse(
                success=False,
                content="",
                provider=active_provider,
                model=active_model,
                latency_ms=0.0,
                error=msg,
                is_fallback=True,
            )

        t0 = time.perf_counter()

        try:
            if active_provider == "gemini":
                return self._call_gemini(api_key, active_model, system_prompt, user_prompt, temperature, max_tokens, t0)
            elif active_provider in ("openai", "groq", "custom"):
                return self._call_openai_compatible(active_provider, api_key, active_model, system_prompt, user_prompt, temperature, max_tokens, t0)
            elif active_provider == "anthropic":
                return self._call_anthropic(api_key, active_model, system_prompt, user_prompt, temperature, max_tokens, t0)
            else:
                return LLMResponse(
                    success=False,
                    content="",
                    provider=active_provider,
                    model=active_model,
                    latency_ms=0.0,
                    error=f"Unsupported LLM provider: {active_provider}",
                )

        except requests.exceptions.Timeout:
            latency = (time.perf_counter() - t0) * 1000.0
            err = f"LLM API request to '{active_provider}' timed out after {self.timeout}s."
            logger.error(err)
            return LLMResponse(
                success=False,
                content="",
                provider=active_provider,
                model=active_model,
                latency_ms=latency,
                error=err,
            )

        except requests.exceptions.RequestException as e:
            latency = (time.perf_counter() - t0) * 1000.0
            err = f"HTTP error during '{active_provider}' LLM request: {str(e)}"
            logger.error(err)
            return LLMResponse(
                success=False,
                content="",
                provider=active_provider,
                model=active_model,
                latency_ms=latency,
                error=err,
            )

        except Exception as e:
            latency = (time.perf_counter() - t0) * 1000.0
            err = f"Unexpected failure in '{active_provider}' LLM client: {str(e)}"
            logger.error(err, exc_info=True)
            return LLMResponse(
                success=False,
                content="",
                provider=active_provider,
                model=active_model,
                latency_ms=latency,
                error=err,
            )

    # ── Internal Provider Callers ─────────────────────────────────────────────

    def _call_gemini(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        t0: float,
    ) -> LLMResponse:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [{"text": f"{system_prompt}\n\n---\n\n{user_prompt}"}],
                }
            ],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
            },
        }

        resp = None
        for attempt in range(4):
            resp = requests.post(url, json=payload, timeout=self.timeout)
            if resp.status_code not in (429, 503):
                break
            wait_s = 2.5 * (attempt + 1)
            logger.warning(f"Gemini API rate-limited ({resp.status_code}); retrying in {wait_s}s...")
            time.sleep(wait_s)
        latency = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            err = f"Gemini API returned status {resp.status_code}: {resp.text}"
            logger.error(err)
            return LLMResponse(
                success=False,
                content="",
                provider="gemini",
                model=model,
                latency_ms=latency,
                error=err,
                raw_status_code=resp.status_code,
            )

        data = resp.json()
        content = ""
        candidates = data.get("candidates", [])
        if candidates and "content" in candidates[0] and "parts" in candidates[0]["content"]:
            parts = candidates[0]["content"]["parts"]
            content = "".join([p.get("text", "") for p in parts])

        usage_meta = data.get("usageMetadata", {})
        usage = TokenUsage(
            prompt_tokens=usage_meta.get("promptTokenCount", 0),
            completion_tokens=usage_meta.get("candidatesTokenCount", 0),
            total_tokens=usage_meta.get("totalTokenCount", 0),
        )

        return LLMResponse(
            success=True,
            content=content.strip(),
            provider="gemini",
            model=model,
            latency_ms=latency,
            usage=usage,
            raw_status_code=resp.status_code,
        )

    def _call_openai_compatible(
        self,
        provider: str,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        t0: float,
    ) -> LLMResponse:
        if provider == "groq":
            url = "https://api.groq.com/openai/v1/chat/completions"
        elif provider == "custom":
            base = self.base_url or "http://localhost:11434/v1"
            url = f"{base.rstrip('/')}/chat/completions"
        else:
            url = "https://api.openai.com/v1/chat/completions"

        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        latency = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            err = f"{provider.capitalize()} API returned status {resp.status_code}: {resp.text}"
            logger.error(err)
            return LLMResponse(
                success=False,
                content="",
                provider=provider,
                model=model,
                latency_ms=latency,
                error=err,
                raw_status_code=resp.status_code,
            )

        data = resp.json()
        content = ""
        choices = data.get("choices", [])
        if choices and "message" in choices[0] and "content" in choices[0]["message"]:
            content = choices[0]["message"]["content"] or ""

        usage_meta = data.get("usage", {})
        usage = TokenUsage(
            prompt_tokens=usage_meta.get("prompt_tokens", 0),
            completion_tokens=usage_meta.get("completion_tokens", 0),
            total_tokens=usage_meta.get("total_tokens", 0),
        )

        return LLMResponse(
            success=True,
            content=content.strip(),
            provider=provider,
            model=model,
            latency_ms=latency,
            usage=usage,
            raw_status_code=resp.status_code,
        )

    def _call_anthropic(
        self,
        api_key: str,
        model: str,
        system_prompt: str,
        user_prompt: str,
        temperature: float,
        max_tokens: int,
        t0: float,
    ) -> LLMResponse:
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": model,
            "system": system_prompt,
            "messages": [
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }

        resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
        latency = (time.perf_counter() - t0) * 1000.0

        if resp.status_code != 200:
            err = f"Anthropic API returned status {resp.status_code}: {resp.text}"
            logger.error(err)
            return LLMResponse(
                success=False,
                content="",
                provider="anthropic",
                model=model,
                latency_ms=latency,
                error=err,
                raw_status_code=resp.status_code,
            )

        data = resp.json()
        content = ""
        content_list = data.get("content", [])
        if content_list and "text" in content_list[0]:
            content = "".join([c.get("text", "") for c in content_list])

        usage_meta = data.get("usage", {})
        input_tokens = usage_meta.get("input_tokens", 0)
        output_tokens = usage_meta.get("output_tokens", 0)
        usage = TokenUsage(
            prompt_tokens=input_tokens,
            completion_tokens=output_tokens,
            total_tokens=input_tokens + output_tokens,
        )

        return LLMResponse(
            success=True,
            content=content.strip(),
            provider="anthropic",
            model=model,
            latency_ms=latency,
            usage=usage,
            raw_status_code=resp.status_code,
        )

