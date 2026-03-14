"""
User model — covers Admin, Team Leader, and Employee roles.

Employees have a ``face_embedding`` column backed by pgvector for
high-speed cosine-similarity lookups during real-time recognition.
"""

from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone

from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


class Base(DeclarativeBase):
    """Shared declarative base for all models."""

    pass


class UserRole(str, enum.Enum):
    """System roles as defined in Memory.md §2."""

    ADMIN = "admin"
    LEADER = "leader"
    EMPLOYEE = "employee"


class User(Base):
    """
    Unified user table.

    * **Admin** — manages leaders and assigns subordinates.
    * **Leader** — performs face-recognition attendance for self + team.
    * **Employee** — a team member whose attendance is recorded.
    """

    __tablename__ = "users"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # ── Identity ─────────────────────────────────────────────────────
    employee_id: Mapped[str] = mapped_column(
        String(20), unique=True, nullable=False, comment="e.g. emp_001"
    )
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, nullable=False)
    hashed_password: Mapped[str] = mapped_column(Text, nullable=False)

    # ── Role & Hierarchy ─────────────────────────────────────────────
    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role"),
        nullable=False,
        default=UserRole.EMPLOYEE,
    )
    leader_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id"),
        nullable=True,
        comment="FK to the assigned Team Leader (null for Admin/Leader)",
    )

    # ── Face Recognition ─────────────────────────────────────────────
    face_embedding: Mapped[list[float] | None] = mapped_column(
        Vector(512),  # InsightFace buffalo_l produces 512-d embeddings
        nullable=True,
        comment="512-dimensional face embedding from InsightFace",
    )

    # ── Flags ────────────────────────────────────────────────────────
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)

    # ── Timestamps ───────────────────────────────────────────────────
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        onupdate=lambda: datetime.now(timezone.utc),
    )

    # ── Relationships ────────────────────────────────────────────────
    subordinates: Mapped[list["User"]] = relationship(
        "User",
        back_populates="leader",
        foreign_keys=[leader_id],
    )
    leader: Mapped["User | None"] = relationship(
        "User",
        back_populates="subordinates",
        remote_side="User.id",
        foreign_keys=[leader_id],
    )
    attendances: Mapped[list["Attendance"]] = relationship(
        "Attendance",
        back_populates="user",
        cascade="all, delete-orphan",
    )

    # ── Indexes ──────────────────────────────────────────────────────
    __table_args__ = (
        Index("ix_users_role", "role"),
        Index("ix_users_leader_id", "leader_id"),
    )

    def __repr__(self) -> str:
        return f"<User {self.employee_id} ({self.role.value})>"


# Avoid circular import — Attendance is imported in db/base.py
from app.models.attendance import Attendance  # noqa: E402, F401
