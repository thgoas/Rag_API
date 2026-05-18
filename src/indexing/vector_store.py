from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)
from sentence_transformers import SentenceTransformer

from src.ingestion.chunker import Chunk

_MODEL_NAME = "BAAI/bge-m3"
_EMBEDDING_DIM = 1024  # bge-m3 output dimension


@dataclass
class IndexedChunk:
    id: str
    chunk: Chunk
    score: float = 0.0


class QdrantIndexer:
    def __init__(
        self,
        host: str = "localhost",
        port: int = 6333,
        collection: str = "rag_abys",
    ) -> None:
        self.collection = collection
        self._client = QdrantClient(host=host, port=port)
        self._model = SentenceTransformer(_MODEL_NAME)
        self._ensure_collection()

    # ------------------------------------------------------------------ public

    def index(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        texts = [c.content for c in chunks]
        embeddings = self._model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        points = [
            PointStruct(
                id=str(uuid4()),
                vector=emb.tolist(),
                payload={"content": chunk.content, "chunk_index": chunk.chunk_index, **chunk.metadata},
            )
            for chunk, emb in zip(chunks, embeddings)
        ]
        self._client.upsert(collection_name=self.collection, points=points)

    def search(
        self,
        query: str,
        top_k: int = 5,
        metadata_filter: dict[str, Any] | None = None,
    ) -> list[IndexedChunk]:
        query_vec = self._model.encode(query, normalize_embeddings=True).tolist()
        qdrant_filter = self._build_filter(metadata_filter) if metadata_filter else None
        response = self._client.query_points(
            collection_name=self.collection,
            query=query_vec,
            limit=top_k,
            query_filter=qdrant_filter,
            with_payload=True,
        )
        return [
            IndexedChunk(
                id=str(hit.id),
                chunk=Chunk(
                    content=hit.payload["content"],
                    chunk_index=hit.payload.get("chunk_index", 0),
                    metadata={k: v for k, v in hit.payload.items() if k not in ("content", "chunk_index")},
                ),
                score=hit.score,
            )
            for hit in response.points
        ]

    def delete(self, metadata_filter: dict[str, Any]) -> None:
        """Delete all points matching the given metadata filter."""
        self._client.delete(
            collection_name=self.collection,
            points_selector=self._build_filter(metadata_filter),
        )

    def list_documents(self, user_id: str) -> list[dict[str, Any]]:
        """Return unique documents (filename + metadata) for a user."""
        qdrant_filter = self._build_filter({"user_id": user_id})
        seen: dict[str, dict[str, Any]] = {}
        offset = None

        while True:
            result, next_offset = self._client.scroll(
                collection_name=self.collection,
                scroll_filter=qdrant_filter,
                limit=100,
                offset=offset,
                with_payload=True,
            )
            for point in result:
                filename = point.payload.get("filename", "unknown")
                if filename not in seen:
                    seen[filename] = {
                        "filename": filename,
                        "type": point.payload.get("type"),
                        "modified_at": point.payload.get("modified_at"),
                    }
            if next_offset is None:
                break
            offset = next_offset

        return list(seen.values())

    # ----------------------------------------------------------------- private

    def _ensure_collection(self) -> None:
        existing = {c.name for c in self._client.get_collections().collections}
        if self.collection not in existing:
            self._client.create_collection(
                collection_name=self.collection,
                vectors_config=VectorParams(size=_EMBEDDING_DIM, distance=Distance.COSINE),
            )

    def _build_filter(self, filters: dict[str, Any]) -> Filter:
        conditions = [
            FieldCondition(key=key, match=MatchValue(value=value))
            for key, value in filters.items()
        ]
        return Filter(must=conditions)
