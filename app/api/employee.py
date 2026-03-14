"""
Employee CRUD routes.

* **List / Get** — Admin or Team Leader.
* **Create / Update / Delete** — Admin only.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import require_admin, require_leader_or_admin
from app.core.security import hash_password
from app.db.session import get_db
from app.models.user import User
from app.schemas.schemas import UserCreate, UserOut, UserUpdate

router = APIRouter(prefix="/employees", tags=["Employees"])


# ── List ─────────────────────────────────────────────────────────────
@router.get("/", response_model=list[UserOut])
async def list_employees(
    skip: int = 0,
    limit: int = 50,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_leader_or_admin),
):
    """Return a paginated list of all users."""
    result = await db.execute(select(User).offset(skip).limit(limit))
    return result.scalars().all()


# ── Get by ID ────────────────────────────────────────────────────────
@router.get("/{user_id}", response_model=UserOut)
async def get_employee(
    user_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_leader_or_admin),
):
    """Return a single user by UUID."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Employee not found")
    return user


# ── Create ───────────────────────────────────────────────────────────
@router.post("/", response_model=UserOut, status_code=status.HTTP_201_CREATED)
async def create_employee(
    body: UserCreate,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_admin),
):
    """Create a new user (Admin, Leader, or Employee). Admin only."""
    existing = await db.execute(
        select(User).where(
            (User.email == body.email) | (User.employee_id == body.employee_id)
        )
    )
    if existing.scalar_one_or_none():
        raise HTTPException(status.HTTP_409_CONFLICT, "Email or Employee ID already exists")

    user = User(
        employee_id=body.employee_id,
        full_name=body.full_name,
        email=body.email,
        hashed_password=hash_password(body.password),
        role=body.role,
        leader_id=body.leader_id,
    )
    db.add(user)
    await db.flush()
    await db.refresh(user)
    return user


# ── Update ───────────────────────────────────────────────────────────
@router.patch("/{user_id}", response_model=UserOut)
async def update_employee(
    user_id: uuid.UUID,
    body: UserUpdate,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_admin),
):
    """Partially update an employee record. Admin only."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Employee not found")

    update_data = body.model_dump(exclude_unset=True)
    for field, value in update_data.items():
        setattr(user, field, value)

    await db.flush()
    await db.refresh(user)
    return user


# ── Delete ───────────────────────────────────────────────────────────
@router.delete("/{user_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_employee(
    user_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_admin),
):
    """Soft-delete an employee (set ``is_active = False``). Admin only."""
    user = await db.get(User, user_id)
    if not user:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Employee not found")

    user.is_active = False
    await db.flush()
