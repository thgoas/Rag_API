from __future__ import annotations

import secrets
from datetime import datetime
from pathlib import Path
from typing import Optional
from uuid import uuid4

from sqlmodel import Field, Session, SQLModel, create_engine

_DB_PATH = Path(__file__).parents[2] / "data" / "users.db"


def _new_api_key() -> str:
    # rag_usr_ + 43 url-safe chars = 51 chars total, ~258 bits of entropy
    return "rag_usr_" + secrets.token_urlsafe(32)


class User(SQLModel, table=True):
    id: str = Field(default_factory=lambda: str(uuid4()), primary_key=True)
    email: str = Field(unique=True, index=True)
    hashed_password: str
    name: str
    api_key: str = Field(default_factory=_new_api_key, unique=True, index=True)
    is_active: bool = Field(default=True)
    is_admin: bool = Field(default=False)
    created_at: datetime = Field(default_factory=datetime.utcnow)
    # LLM config — when set, overrides global settings.yaml for this user
    llm_provider: Optional[str] = Field(default=None)   # anthropic|openai|lmstudio|ollama|gemini
    llm_model: Optional[str] = Field(default=None)
    llm_base_url: Optional[str] = Field(default=None)   # needed for lmstudio/ollama
    llm_max_tokens: Optional[int] = Field(default=None)


_engine: Optional[object] = None


def get_engine():
    global _engine
    if _engine is None:
        _DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        _engine = create_engine(
            f"sqlite:///{_DB_PATH}",
            connect_args={"check_same_thread": False},
        )
        SQLModel.metadata.create_all(_engine)
    return _engine


def get_session():
    with Session(get_engine()) as session:
        yield session
