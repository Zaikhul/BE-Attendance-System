"""
Attendance HTTP endpoints — log queries.

Protected by ``require_leader_or_admin``.
"""

from __future__ import annotations

import uuid
from datetime import date

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.dependencies import require_leader_or_admin
from app.db.session import get_db
from app.models.attendance import Attendance
from app.models.user import User
from app.schemas.schemas import AttendanceOut

router = APIRouter(prefix="/attendance", tags=["Attendance"])


@router.get("/", response_model=list[AttendanceOut])
async def list_attendance(
    date_from: date | None = Query(None),
    date_to: date | None = Query(None),
    user_id: uuid.UUID | None = Query(None),
    skip: int = 0,
    limit: int = 100,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_leader_or_admin),
):
    """
    Query attendance logs with optional filters.

    * ``date_from`` / ``date_to`` — date range (inclusive).
    * ``user_id``                  — filter by specific employee.
    """
    stmt = select(Attendance)

    if user_id:
        stmt = stmt.where(Attendance.user_id == user_id)
    if date_from:
        stmt = stmt.where(Attendance.attendance_date >= date_from)
    if date_to:
        stmt = stmt.where(Attendance.attendance_date <= date_to)

    stmt = stmt.order_by(Attendance.attendance_date.desc()).offset(skip).limit(limit)
    result = await db.execute(stmt)
    return result.scalars().all()


@router.get("/{attendance_id}", response_model=AttendanceOut)
async def get_attendance(
    attendance_id: uuid.UUID,
    db: AsyncSession = Depends(get_db),
    _caller: User = Depends(require_leader_or_admin),
):
    """Retrieve a single attendance record."""
    record = await db.get(Attendance, attendance_id)
    if not record:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Attendance record not found")
    return record
