"""LLM provider abstraction.

Supported providers (set via config/settings.yaml → generation.provider):
  anthropic   — Anthropic API (requires ANTHROPIC_API_KEY)
  openai      — OpenAI API   (requires OPENAI_API_KEY)
  lmstudio    — LM Studio local server (no key needed)
  ollama      — Ollama local server    (no key needed)
  gemini      — Google Gemini via OpenAI-compatible endpoint (requires GEMINI_API_KEY)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from typing import Any, Dict


class BaseLLMProvider(ABC):
    @abstractmethod
    def complete(self, system: str, user: str, max_tokens: int) -> str: ...


# ─────────────────────────── Anthropic ──────────────────────────────────────

class AnthropicProvider(BaseLLMProvider):
    def __init__(self, model: str) -> None:
        import anthropic
        self._model = model
        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return next((b.text for b in msg.content if b.type == "text"), "")


# ─────────────────────── OpenAI-compatible (shared) ─────────────────────────

class OpenAICompatProvider(BaseLLMProvider):
    """Covers OpenAI, LM Studio, Ollama, and Gemini."""

    def __init__(self, model: str, base_url: str, api_key: str) -> None:
        from openai import OpenAI
        self._model = model
        self._client = OpenAI(base_url=base_url, api_key=api_key)

    def complete(self, system: str, user: str, max_tokens: int) -> str:
        response = self._client.chat.completions.create(
            model=self._model,
            max_tokens=max_tokens,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        )
        return response.choices[0].message.content or ""


# ────────────────────────────── Factory ─────────────────────────────────────

def build_provider(cfg: dict[str, Any]) -> BaseLLMProvider:
    """Instantiate the provider described in *cfg* (the generation section)."""
    name = cfg.get("provider", "anthropic").lower()

    if name == "anthropic":
        c = cfg.get("anthropic", {})
        return AnthropicProvider(model=c.get("model", "claude-sonnet-4-5"))

    if name == "openai":
        c = cfg.get("openai", {})
        return OpenAICompatProvider(
            model=c.get("model", "gpt-4o"),
            base_url=c.get("base_url", "https://api.openai.com/v1"),
            api_key=os.environ.get("OPENAI_API_KEY", ""),
        )

    if name == "lmstudio":
        c = cfg.get("lmstudio", {})
        return OpenAICompatProvider(
            model=c.get("model", "local-model"),
            base_url=c.get("base_url", "http://localhost:1234/v1"),
            api_key="lm-studio",
        )

    if name == "ollama":
        c = cfg.get("ollama", {})
        return OpenAICompatProvider(
            model=c.get("model", "llama3.2"),
            base_url=c.get("base_url", "http://localhost:11434/v1"),
            api_key="ollama",
        )

    if name == "gemini":
        c = cfg.get("gemini", {})
        return OpenAICompatProvider(
            model=c.get("model", "gemini-2.0-flash"),
            base_url=c.get(
                "base_url",
                "https://generativelanguage.googleapis.com/v1beta/openai/",
            ),
            api_key=os.environ.get("GEMINI_API_KEY", ""),
        )

    raise ValueError(
        f"Unknown provider '{name}'. "
        "Choose: anthropic, openai, lmstudio, ollama, gemini"
    )
