from __future__ import annotations

import os

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.db import get_engine
from src.api.routes.auth import router as auth_router
from src.api.routes.documents import router as documents_router
from src.api.routes.ingest_records import router as ingest_records_router
from src.api.routes.query import router as query_router

app = FastAPI(title="RAG Abys API", version="0.1.0")

_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def on_startup() -> None:
    # Ensure SQLite tables exist before the first request
    get_engine()


app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(ingest_records_router)
app.include_router(query_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
