from __future__ import annotations

from typing import Any, Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from sqlmodel import Session, select

# Both schemes are optional so we can try them in order without auto-rejecting
_api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)
_bearer = HTTPBearer(auto_error=False)


def get_current_user(
    api_key_header: Optional[str] = Depends(_api_key_header),
    bearer: Optional[HTTPAuthorizationCredentials] = Depends(_bearer),
) -> dict[str, Any]:
    # Resolve the raw token: X-API-Key takes precedence over Bearer
    token: Optional[str] = api_key_header or (bearer.credentials if bearer else None)

    if not token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Use X-API-Key header or Authorization: Bearer <key>",
        )

    # Lazy import to avoid circular dependency (db imports nothing from auth)
    from src.api.db import User, get_engine
    from sqlmodel import Session

    with Session(get_engine()) as session:
        user = session.exec(select(User).where(User.api_key == token)).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
        )
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Account disabled",
        )

    return {
        "user_id": user.id,
        "email": user.email,
        "name": user.name,
        "created_at": user.created_at.isoformat(),
        "llm_provider": user.llm_provider,
        "llm_model": user.llm_model,
        "llm_base_url": user.llm_base_url,
        "llm_max_tokens": user.llm_max_tokens,
    }
