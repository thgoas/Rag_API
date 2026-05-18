from __future__ import annotations

from typing import Any, Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.api.auth import get_current_user
from src.api.deps import get_chain, get_retriever
from src.generation.providers import build_provider
from src.generation.rag_chain import RAGChain, RAGResponse

router = APIRouter(prefix="/query", tags=["query"])


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: float


def _chain_for_user(user: dict[str, Any]) -> RAGChain:
    """Return a RAGChain using the user's LLM config, or the global one as fallback."""
    provider_name: Optional[str] = user.get("llm_provider")
    if not provider_name:
        return get_chain()

    cfg: dict[str, Any] = {"provider": provider_name}
    provider_cfg: dict[str, Any] = {}
    if user.get("llm_model"):
        provider_cfg["model"] = user["llm_model"]
    if user.get("llm_base_url"):
        provider_cfg["base_url"] = user["llm_base_url"]
    if user.get("llm_max_tokens"):
        provider_cfg["max_tokens"] = user["llm_max_tokens"]
    cfg[provider_name] = provider_cfg

    return RAGChain(provider=build_provider(cfg))


@router.post("", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    user: dict[str, Any] = Depends(get_current_user),
    retriever=Depends(get_retriever),
) -> QueryResponse:
    metadata_filter = {"user_id": user["user_id"]}
    results = retriever.retrieve(body.question, top_k=body.top_k, metadata_filter=metadata_filter)
    chain = _chain_for_user(user)
    response: RAGResponse = chain.run(body.question, results)
    return QueryResponse(
        answer=response.answer,
        citations=response.citations,
        confidence=response.confidence,
    )
