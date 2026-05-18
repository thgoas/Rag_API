from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, UploadFile, status

from src.api.auth import get_current_user
from src.api.deps import get_bm25, get_chunker, get_loader, get_qdrant

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("", status_code=status.HTTP_201_CREATED)
async def ingest_document(
    file: UploadFile,
    user: dict[str, Any] = Depends(get_current_user),
    loader=Depends(get_loader),
    chunker=Depends(get_chunker),
    qdrant=Depends(get_qdrant),
    bm25=Depends(get_bm25),
) -> dict[str, Any]:
    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in (".pdf", ".csv", ".txt"):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Unsupported file type. Use PDF, CSV or TXT.",
        )

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        doc = loader.load(tmp_path)
    finally:
        Path(tmp_path).unlink(missing_ok=True)

    # overwrite filename with the original upload name, inject user_id
    doc.metadata["filename"] = file.filename
    doc.metadata["user_id"] = user["user_id"]

    chunks = chunker.chunk(doc)
    for chunk in chunks:
        chunk.metadata["user_id"] = user["user_id"]

    # remove previous version of same file for this user before re-indexing
    qdrant.delete({"user_id": user["user_id"], "filename": file.filename})
    bm25.delete({"user_id": user["user_id"], "filename": file.filename})

    qdrant.index(chunks)
    bm25.index(chunks)

    return {"filename": file.filename, "chunks": len(chunks), "user_id": user["user_id"]}


@router.get("")
async def list_documents(
    user: dict[str, Any] = Depends(get_current_user),
    qdrant=Depends(get_qdrant),
) -> list[dict[str, Any]]:
    return qdrant.list_documents(user["user_id"])


@router.delete("/{filename:path}", status_code=status.HTTP_200_OK)
async def delete_document(
    filename: str,
    user: dict[str, Any] = Depends(get_current_user),
    qdrant=Depends(get_qdrant),
    bm25=Depends(get_bm25),
) -> dict[str, Any]:
    qdrant.delete({"user_id": user["user_id"], "filename": filename})
    removed = bm25.delete({"user_id": user["user_id"], "filename": filename})
    return {"filename": filename, "deleted": True, "bm25_chunks_removed": removed}
