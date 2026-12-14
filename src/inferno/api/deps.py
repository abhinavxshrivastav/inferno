"""Shared FastAPI dependencies."""

from __future__ import annotations

from typing import Annotated

from fastapi import Depends, Header, HTTPException, status
from sqlalchemy.orm import Session

from inferno.db.session import get_db
from inferno.settings import settings

DbSession = Annotated[Session, Depends(get_db)]


def require_worker_token(authorization: Annotated[str | None, Header()] = None) -> None:
    """Workers are a different trust boundary from dashboard users.

    A worker can claim jobs and write results, so it carries a bearer token. Read-only
    dashboard endpoints stay open, which is what makes a public demo possible.
    """
    expected = f"Bearer {settings.worker_token}"
    if not authorization or authorization != expected:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="worker token required (set INFERNO_WORKER_TOKEN on both sides)",
            headers={"WWW-Authenticate": "Bearer"},
        )


WorkerAuth = Annotated[None, Depends(require_worker_token)]
