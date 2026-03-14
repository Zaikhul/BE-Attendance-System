"""
Pydantic schemas for request / response validation.
"""

from __future__ import annotations

import uuid
from datetime import date, datetime

from pydantic import BaseModel, EmailStr, Field

from app.models.user import UserRole
from app.models.attendance import AttendanceStatus


# ═══════════════════════════════════════════════════════════════════════
# Auth
# ═══════════════════════════════════════════════════════════════════════
class LoginRequest(BaseModel):
    email: str
    password: str


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


# ═══════════════════════════════════════════════════════════════════════
# User
# ═══════════════════════════════════════════════════════════════════════
class UserCreate(BaseModel):
    employee_id: str = Field(..., max_length=20, examples=["emp_003"])
    full_name: str = Field(..., max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8)
    role: UserRole = UserRole.EMPLOYEE
    leader_id: uuid.UUID | None = None


class UserUpdate(BaseModel):
    full_name: str | None = None
    email: EmailStr | None = None
    role: UserRole | None = None
    leader_id: uuid.UUID | None = None
    is_active: bool | None = None


class UserOut(BaseModel):
    id: uuid.UUID
    employee_id: str
    full_name: str
    email: str
    role: UserRole
    leader_id: uuid.UUID | None
    is_active: bool
    created_at: datetime

    model_config = {"from_attributes": True}


# ═══════════════════════════════════════════════════════════════════════
# Attendance
# ═══════════════════════════════════════════════════════════════════════
class AttendanceOut(BaseModel):
    id: uuid.UUID
    user_id: uuid.UUID
    attendance_date: date
    check_in: datetime | None
    check_out: datetime | None
    status: AttendanceStatus
    day_value: float
    ot_points: float
    recorded_by: uuid.UUID | None
    created_at: datetime

    model_config = {"from_attributes": True}


class AttendanceSummary(BaseModel):
    """Lightweight summary for list views."""
    employee_id: str
    full_name: str
    attendance_date: date
    status: AttendanceStatus
    day_value: float
    ot_points: float


# ═══════════════════════════════════════════════════════════════════════
# Training
# ═══════════════════════════════════════════════════════════════════════
class TrainingResult(BaseModel):
    employee_id: str
    images_processed: int
    embedding_saved: bool
    message: str
