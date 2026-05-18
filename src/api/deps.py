from __future__ import annotations

import os
from functools import lru_cache

from src.generation.rag_chain import RAGChain
from src.indexing.bm25_store import BM25Indexer
from src.indexing.vector_store import QdrantIndexer
from src.ingestion.chunker import SemanticChunker
from src.ingestion.loader import DocumentLoader
from src.retrieval.hybrid_retriever import HybridRetriever


@lru_cache(maxsize=1)
def _qdrant() -> QdrantIndexer:
    host = os.environ.get("QDRANT_HOST", "localhost")
    port = int(os.environ.get("QDRANT_PORT", "6333"))
    return QdrantIndexer(host=host, port=port)


@lru_cache(maxsize=1)
def _bm25() -> BM25Indexer:
    return BM25Indexer()


@lru_cache(maxsize=1)
def _retriever() -> HybridRetriever:
    return HybridRetriever(_qdrant(), _bm25())


@lru_cache(maxsize=1)
def _chain() -> RAGChain:
    return RAGChain()


@lru_cache(maxsize=1)
def _loader() -> DocumentLoader:
    return DocumentLoader()


@lru_cache(maxsize=1)
def _chunker() -> SemanticChunker:
    return SemanticChunker()


# FastAPI dependency functions (not cached themselves — they delegate to singletons)
def get_qdrant() -> QdrantIndexer:
    return _qdrant()


def get_bm25() -> BM25Indexer:
    return _bm25()


def get_retriever() -> HybridRetriever:
    return _retriever()


def get_chain() -> RAGChain:
    return _chain()


def get_loader() -> DocumentLoader:
    return _loader()


def get_chunker() -> SemanticChunker:
    return _chunker()
