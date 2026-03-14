"""
Authentication & authorization dependencies for FastAPI.

Provides reusable ``Depends()`` callables for JWT validation and
role-based access control (RBAC).
"""

from __future__ import annotations

import uuid

from fastapi import Depends, HTTPException, Query, status
from fastapi.security import OAuth2PasswordBearer
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import decode_access_token
from app.db.session import get_db
from app.models.user import User, UserRole

oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/v1/auth/login")


# ── Core dependency ─────────────────────────────────────────────────

async def get_current_user(
    token: str = Depends(oauth2_scheme),
    db: AsyncSession = Depends(get_db),
) -> User:
    """
    Decode the JWT from the ``Authorization: Bearer`` header, load the
    user from the database and return it.

    Raises ``401`` if the token is invalid or the user does not exist.
    """
    payload = decode_access_token(token)
    if payload is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    user_id_str: str | None = payload.get("sub")
    if user_id_str is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token payload missing subject",
        )

    try:
        uid = uuid.UUID(user_id_str)
    except ValueError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid user identifier in token",
        )

    user = await db.get(User, uid)
    if user is None or not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="User not found or deactivated",
        )

    return user


# ── Role guards ─────────────────────────────────────────────────────

async def require_admin(
    user: User = Depends(get_current_user),
) -> User:
    """Allow only ``admin`` role. Raises ``403`` otherwise."""
    if user.role != UserRole.ADMIN:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin privileges required",
        )
    return user


async def require_leader_or_admin(
    user: User = Depends(get_current_user),
) -> User:
    """Allow ``admin`` or ``leader`` role. Raises ``403`` otherwise."""
    if user.role not in (UserRole.ADMIN, UserRole.LEADER):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Admin or Team Leader privileges required",
        )
    return user


# ── WebSocket auth helper ───────────────────────────────────────────

async def authenticate_ws_token(token: str, db: AsyncSession) -> User | None:
    """
    Validate a JWT token for WebSocket connections.

    Returns the ``User`` on success, ``None`` on any failure.
    Used during the WS handshake (token passed as query param).
    """
    payload = decode_access_token(token)
    if payload is None:
        return None

    user_id_str = payload.get("sub")
    if not user_id_str:
        return None

    try:
        uid = uuid.UUID(user_id_str)
    except ValueError:
        return None

    user = await db.get(User, uid)
    if user is None or not user.is_active:
        return None

    if user.role not in (UserRole.ADMIN, UserRole.LEADER):
        return None

    return user
