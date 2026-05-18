from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from src.indexing.bm25_store import BM25Indexer
from src.indexing.vector_store import IndexedChunk, QdrantIndexer
from src.ingestion.chunker import Chunk

# RRF constant — 60 is the standard value from the original paper
_RRF_K = 60


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    sources: list[str] = field(default_factory=list)  # ["semantic", "bm25"]


class HybridRetriever:
    def __init__(self, qdrant: QdrantIndexer, bm25: BM25Indexer) -> None:
        self._qdrant = qdrant
        self._bm25 = bm25

    # ------------------------------------------------------------------ public

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[RetrievalResult]:
        semantic_hits = self._qdrant.search(query, top_k=top_k * 2, metadata_filter=metadata_filter)
        bm25_hits = self._bm25.search(query, top_k=top_k * 2, metadata_filter=metadata_filter)

        fused = self._rrf_fuse(semantic_hits, bm25_hits)
        return fused[:top_k]

    # ----------------------------------------------------------------- private

    def _rrf_fuse(
        self,
        semantic_hits: list[IndexedChunk],
        bm25_hits: list[tuple[Chunk, float]],
    ) -> list[RetrievalResult]:
        rrf_scores: dict[str, float] = {}
        sources: dict[str, list[str]] = {}
        chunks: dict[str, Chunk] = {}

        for rank, hit in enumerate(semantic_hits):
            key = self._chunk_key(hit.chunk)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
            sources.setdefault(key, []).append("semantic")
            chunks[key] = hit.chunk

        for rank, (chunk, _score) in enumerate(bm25_hits):
            key = self._chunk_key(chunk)
            rrf_scores[key] = rrf_scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
            sources.setdefault(key, []).append("bm25")
            chunks.setdefault(key, chunk)

        return [
            RetrievalResult(chunk=chunks[key], score=score, sources=sources[key])
            for key, score in sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        ]

    @staticmethod
    def _chunk_key(chunk: Chunk) -> str:
        filename = chunk.metadata.get("filename", "")
        return f"{filename}::{chunk.chunk_index}"
