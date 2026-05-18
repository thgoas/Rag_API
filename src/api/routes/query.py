from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from src.api.auth import get_current_user
from src.api.deps import get_chain, get_retriever
from src.generation.rag_chain import RAGResponse

router = APIRouter(prefix="/query", tags=["query"])


class QueryRequest(BaseModel):
    question: str
    top_k: int = 3


class QueryResponse(BaseModel):
    answer: str
    citations: list[str]
    confidence: float


@router.post("", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    user: dict[str, Any] = Depends(get_current_user),
    retriever=Depends(get_retriever),
    chain=Depends(get_chain),
) -> QueryResponse:
    metadata_filter = {"user_id": user["user_id"]}
    results = retriever.retrieve(body.question, top_k=body.top_k, metadata_filter=metadata_filter)
    response: RAGResponse = chain.run(body.question, results)
    return QueryResponse(
        answer=response.answer,
        citations=response.citations,
        confidence=response.confidence,
    )
