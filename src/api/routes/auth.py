from __future__ import annotations

from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, status
from passlib.context import CryptContext
from pydantic import BaseModel
from sqlmodel import Session, select

from src.api.db import User, _new_api_key, get_engine, get_session
from src.api.auth import get_current_user

router = APIRouter(prefix="/auth", tags=["auth"])

_pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")


# ------------------------------------------------------------------ schemas

class LLMConfig(BaseModel):
    provider: str                   # anthropic | openai | lmstudio | ollama | gemini
    model: Optional[str] = None
    base_url: Optional[str] = None  # required for lmstudio / ollama
    max_tokens: Optional[int] = None


class RegisterRequest(BaseModel):
    email: str
    password: str
    name: str
    llm: Optional[LLMConfig] = None


class LoginRequest(BaseModel):
    email: str
    password: str


class UserResponse(BaseModel):
    id: str
    email: str
    name: str
    created_at: str


class TokenResponse(BaseModel):
    api_key: str


class RegisterResponse(UserResponse, TokenResponse):
    pass


# ------------------------------------------------------------------ helpers

def _require_admin(current_user: dict = Depends(get_current_user)) -> dict:
    from sqlmodel import Session
    with Session(get_engine()) as session:
        user = session.get(User, current_user["user_id"])
    if not user or not user.is_admin:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Admin access required")
    return current_user


# ------------------------------------------------------------------ routes

@router.post("/register", response_model=RegisterResponse, status_code=status.HTTP_201_CREATED)
def register(
    body: RegisterRequest,
    session: Session = Depends(get_session),
    _: dict = Depends(_require_admin),
) -> RegisterResponse:
    if session.exec(select(User).where(User.email == body.email)).first():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Email already registered")

    user = User(
        email=body.email,
        hashed_password=_pwd.hash(body.password),
        name=body.name,
        llm_provider=body.llm.provider if body.llm else None,
        llm_model=body.llm.model if body.llm else None,
        llm_base_url=body.llm.base_url if body.llm else None,
        llm_max_tokens=body.llm.max_tokens if body.llm else None,
    )
    session.add(user)
    session.commit()
    session.refresh(user)

    return RegisterResponse(
        id=user.id,
        email=user.email,
        name=user.name,
        api_key=user.api_key,
        created_at=user.created_at.isoformat(),
    )


@router.post("/login", response_model=TokenResponse)
def login(body: LoginRequest, session: Session = Depends(get_session)) -> TokenResponse:
    user = session.exec(select(User).where(User.email == body.email)).first()
    if not user or not _pwd.verify(body.password, user.hashed_password):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid credentials",
        )
    if not user.is_active:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Account disabled")
    return TokenResponse(api_key=user.api_key)


@router.post("/rotate", response_model=TokenResponse)
def rotate(
    current_user: dict = Depends(get_current_user),
    session: Session = Depends(get_session),
) -> TokenResponse:
    """Invalidate the current API key and issue a new one."""
    user = session.get(User, current_user["user_id"])
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    user.api_key = _new_api_key()
    session.add(user)
    session.commit()
    session.refresh(user)
    return TokenResponse(api_key=user.api_key)


@router.patch("/users/{user_id}/llm", response_model=UserResponse)
def update_user_llm(
    user_id: str,
    body: LLMConfig,
    session: Session = Depends(get_session),
    _: dict = Depends(_require_admin),
) -> UserResponse:
    """Admin-only: set or update the LLM config for a user."""
    user = session.get(User, user_id)
    if not user:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")
    user.llm_provider = body.provider
    user.llm_model = body.model
    user.llm_base_url = body.base_url
    user.llm_max_tokens = body.max_tokens
    session.add(user)
    session.commit()
    session.refresh(user)
    return UserResponse(
        id=user.id,
        email=user.email,
        name=user.name,
        created_at=user.created_at.isoformat(),
    )


@router.get("/me", response_model=UserResponse)
def me(current_user: dict = Depends(get_current_user)) -> UserResponse:
    return UserResponse(
        id=current_user["user_id"],
        email=current_user["email"],
        name=current_user["name"],
        created_at=current_user.get("created_at", ""),
    )
