from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel

from src.api.auth import get_current_user
from src.api.deps import get_bm25, get_chunker, get_qdrant
from src.ingestion.loader import Document

router = APIRouter(prefix="/ingest", tags=["ingest"])


class RecordsIngestRequest(BaseModel):
    records: list[dict[str, Any]]
    text_field: str
    metadata_fields: list[str] = []
    source_name: str


class RecordsIngestResponse(BaseModel):
    source_name: str
    rows_processed: int
    chunks_indexed: int
    user_id: str


@router.post("/records", response_model=RecordsIngestResponse, status_code=status.HTTP_201_CREATED)
def ingest_records(
    body: RecordsIngestRequest,
    user: dict[str, Any] = Depends(get_current_user),
    chunker=Depends(get_chunker),
    qdrant=Depends(get_qdrant),
    bm25=Depends(get_bm25),
) -> RecordsIngestResponse:
    if not body.records:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="records list is empty",
        )

    first = body.records[0]
    if body.text_field not in first:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Field '{body.text_field}' not found. Available fields: {list(first.keys())}",
        )

    # Replace previous data for this source + user before re-indexing
    qdrant.delete({"user_id": user["user_id"], "filename": body.source_name})
    bm25.delete({"user_id": user["user_id"], "filename": body.source_name})

    all_chunks = []
    for record in body.records:
        text = str(record.get(body.text_field) or "").strip()
        if not text:
            continue

        meta = {f: str(record[f]) for f in body.metadata_fields if f in record}
        doc = Document(
            content=text,
            metadata={
                "filename": body.source_name,
                "user_id": user["user_id"],
                "type": "records",
                **meta,
            },
        )
        all_chunks.extend(chunker.chunk(doc))

    if all_chunks:
        qdrant.index(all_chunks)
        bm25.index(all_chunks)

    return RecordsIngestResponse(
        source_name=body.source_name,
        rows_processed=len(body.records),
        chunks_indexed=len(all_chunks),
        user_id=user["user_id"],
    )
