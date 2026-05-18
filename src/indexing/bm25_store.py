from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from rank_bm25 import BM25Okapi

from src.ingestion.chunker import Chunk

_DEFAULT_INDEX_PATH = Path(__file__).parents[2] / "config" / "bm25_index.pkl"


class BM25Indexer:
    def __init__(self, index_path: str | Path = _DEFAULT_INDEX_PATH) -> None:
        self.index_path = Path(index_path)
        self._chunks: list[Chunk] = []
        self._bm25: BM25Okapi | None = None
        self._load()

    # ------------------------------------------------------------------ public

    def index(self, chunks: list[Chunk]) -> None:
        """Add chunks, replacing any existing chunks with the same filename+user_id."""
        if not chunks:
            return
        key = self._doc_key(chunks[0])
        self._chunks = [c for c in self._chunks if self._doc_key(c) != key]
        self._chunks.extend(chunks)
        self._rebuild()
        self._save()

    def delete(self, metadata_filter: dict[str, Any]) -> int:
        """Remove all chunks matching filter. Returns number of chunks removed."""
        before = len(self._chunks)
        self._chunks = [
            c for c in self._chunks if not self._matches_filter(c, metadata_filter)
        ]
        removed = before - len(self._chunks)
        if removed:
            self._rebuild()
            self._save()
        return removed

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[tuple[Chunk, float]]:
        if self._bm25 is None:
            return []

        tokens = self._tokenize(query)
        scores = self._bm25.get_scores(tokens)

        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)

        results: list[tuple[Chunk, float]] = []
        for idx, score in ranked:
            if len(results) >= top_k:
                break
            chunk = self._chunks[idx]
            if metadata_filter and not self._matches_filter(chunk, metadata_filter):
                continue
            results.append((chunk, float(score)))

        return results

    def load(self) -> None:
        self._load()

    # ----------------------------------------------------------------- private

    def _doc_key(self, chunk: Chunk) -> str:
        return f"{chunk.metadata.get('user_id', '')}::{chunk.metadata.get('filename', '')}"

    def _tokenize(self, text: str) -> list[str]:
        return text.lower().split()

    def _rebuild(self) -> None:
        if not self._chunks:
            self._bm25 = None
            return
        tokenized = [self._tokenize(c.content) for c in self._chunks]
        self._bm25 = BM25Okapi(tokenized)

    def _save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        with self.index_path.open("wb") as fh:
            pickle.dump({"chunks": self._chunks, "bm25": self._bm25}, fh)

    def _load(self) -> None:
        if not self.index_path.exists():
            return
        with self.index_path.open("rb") as fh:
            data = pickle.load(fh)
        self._chunks = data["chunks"]
        self._bm25 = data["bm25"]

    def _matches_filter(self, chunk: Chunk, filters: dict[str, Any]) -> bool:
        return all(chunk.metadata.get(k) == v for k, v in filters.items())
