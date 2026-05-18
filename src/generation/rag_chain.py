from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from src.generation.providers import BaseLLMProvider, build_provider
from src.retrieval.hybrid_retriever import RetrievalResult

_DEFAULT_CONFIG = Path(__file__).parents[2] / "config" / "settings.yaml"

_SYSTEM_PROMPT = """\
You are a precise research assistant. You receive a user query and a set of retrieved
document chunks. Answer the query using ONLY the provided context.

Rules:
1. Cite every claim with the source filename and chunk index (e.g. [report.pdf:2]).
2. If the context does not contain enough information to answer, say so explicitly.
3. Return your response as a single valid JSON object with exactly these keys:
   - "answer": your full answer (markdown allowed inside the string)
   - "citations": list of strings, each in the format "filename:chunk_index"
   - "confidence": float between 0.0 and 1.0 reflecting how well the context supports the answer
"""

_USER_TEMPLATE = """\
## Retrieved context

{context}

## Query

{query}

Respond with a single JSON object following the schema described in the system prompt.\
"""


@dataclass
class RAGResponse:
    answer: str
    citations: list[str]
    confidence: float
    raw_results: list[RetrievalResult] = field(default_factory=list)


class RAGChain:
    def __init__(
        self,
        provider: BaseLLMProvider | None = None,
        config_path: str | Path = _DEFAULT_CONFIG,
    ) -> None:
        if provider is not None:
            self._provider = provider
        else:
            cfg = self._load_config(Path(config_path))
            self._provider = build_provider(cfg.get("generation", {}))

        gen_cfg = self._load_config(Path(config_path)).get("generation", {})
        provider_cfg = gen_cfg.get(gen_cfg.get("provider", "anthropic"), {})
        self._max_tokens: int = provider_cfg.get("max_tokens", 4096)

    # ------------------------------------------------------------------ public

    def run(self, query: str, results: list[RetrievalResult]) -> RAGResponse:
        context = self._build_context(results)
        user_msg = _USER_TEMPLATE.format(context=context, query=query)
        raw_text = self._provider.complete(_SYSTEM_PROMPT, user_msg, self._max_tokens)
        return self._parse_response(raw_text, results)

    # ----------------------------------------------------------------- private

    def _load_config(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def _build_context(self, results: list[RetrievalResult]) -> str:
        parts: list[str] = []
        for r in results:
            m = r.chunk.metadata
            label = f"{m.get('filename', 'unknown')}:{r.chunk.chunk_index}"
            parts.append(f"[{label}] (score={r.score:.4f})\n{r.chunk.content}")
        return "\n\n---\n\n".join(parts)

    def _parse_response(
        self, raw: str, results: list[RetrievalResult]
    ) -> RAGResponse:
        text = raw.strip()
        if text.startswith("```"):
            text = text.split("```", 2)[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.rsplit("```", 1)[0].strip()

        try:
            data = json.loads(text)
            return RAGResponse(
                answer=str(data.get("answer", raw)),
                citations=list(data.get("citations", [])),
                confidence=float(data.get("confidence", 0.0)),
                raw_results=results,
            )
        except (json.JSONDecodeError, ValueError):
            citations = [
                f"{r.chunk.metadata.get('filename', 'unknown')}:{r.chunk.chunk_index}"
                for r in results
            ]
            return RAGResponse(
                answer=raw,
                citations=citations,
                confidence=0.5,
                raw_results=results,
            )
