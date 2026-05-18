from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routes.documents import router as documents_router
from src.api.routes.query import router as query_router

app = FastAPI(title="RAG Abys API", version="0.1.0")

# Allow Next.js dev server and production domain — set CORS_ORIGINS env var
# to a comma-separated list to override, e.g. "https://myapp.com"
import os

_origins = [o.strip() for o in os.environ.get("CORS_ORIGINS", "http://localhost:3000").split(",")]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(documents_router)
app.include_router(query_router)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}
