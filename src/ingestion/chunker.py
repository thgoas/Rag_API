from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from .loader import Document

_DEFAULT_CONFIG = Path(__file__).parents[2] / "config" / "settings.yaml"
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    content: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)


class SemanticChunker:
    def __init__(self, config_path: str | Path = _DEFAULT_CONFIG) -> None:
        cfg = self._load_config(Path(config_path)).get("chunker", {})
        self.chunk_size: int = cfg.get("chunk_size", 512)
        self.overlap: float = cfg.get("overlap", 0.2)

    # ------------------------------------------------------------------ public

    def chunk(self, document: Document) -> list[Chunk]:
        sentences = self._split_sentences(document.content)
        groups = self._group_sentences(sentences)
        return [
            Chunk(content=text, chunk_index=i, metadata=dict(document.metadata))
            for i, text in enumerate(groups)
        ]

    # ----------------------------------------------------------------- private

    def _load_config(self, path: Path) -> dict:
        if not path.exists():
            return {}
        with path.open(encoding="utf-8") as fh:
            return yaml.safe_load(fh) or {}

    def _split_sentences(self, text: str) -> list[str]:
        return [s.strip() for s in _SENTENCE_BOUNDARY.split(text) if s.strip()]

    def _group_sentences(self, sentences: list[str]) -> list[str]:
        if not sentences:
            return []

        chunks: list[str] = []
        i = 0
        while i < len(sentences):
            group: list[str] = []
            char_count = 0
            j = i
            while j < len(sentences) and char_count < self.chunk_size:
                group.append(sentences[j])
                char_count += len(sentences[j]) + 1  # +1 for the space
                j += 1

            chunks.append(" ".join(group))

            # step forward by (1 - overlap) fraction of sentences consumed,
            # guaranteeing at least one sentence of progress to avoid infinite loops
            consumed = j - i
            step = max(1, math.floor(consumed * (1.0 - self.overlap)))
            i += step

        return chunks
