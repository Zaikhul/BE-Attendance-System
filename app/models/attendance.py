"""
Attendance model — stores daily IN / OUT timestamps, derived status
fields (Late, Half-day), and calculated OT points.

Business rules (from Memory.md §3):
    - Check-In : 07:30 WIB   |   Check-Out : 16:30 WIB
    - LATE     : IN > 08:00 WIB
    - HALF-DAY : IN > 08:00 AND OUT < 15:00 (day_value = 0.5)
    - OT       : +0.5 pts per 30 min early-IN or late-OUT
"""

from __future__ import annotations

import enum
import uuid
from datetime import date, datetime, timezone

from sqlalchemy import (
    Date,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.user import Base


class AttendanceStatus(str, enum.Enum):
    """Derived attendance status for the day."""

    PRESENT = "present"
    LATE = "late"
    HALF_DAY = "half_day"
    ABSENT = "absent"


class Attendance(Base):
    """One row per employee per calendar day."""

    __tablename__ = "attendances"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        primary_key=True,
        default=uuid.uuid4,
    )

    # ── Foreign Key ──────────────────────────────────────────────────
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        nullable=False,
    )

    # ── Date Partition ───────────────────────────────────────────────
    attendance_date: Mapped[date] = mapped_column(
        Date, nullable=False, comment="Calendar date (WIB)"
    )

    # ── Timestamps ───────────────────────────────────────────────────
    check_in: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    check_out: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )

    # ── Computed Fields (set by attendance_logic service) ────────────
    status: Mapped[AttendanceStatus] = mapped_column(
        Enum(AttendanceStatus, name="attendance_status"),
        nullable=False,
        default=AttendanceStatus.PRESENT,
    )
    day_value: Mapped[float] = mapped_column(
        Float, nullable=False, default=1.0, comment="1.0 = full day, 0.5 = half day"
    )
    ot_points: Mapped[float] = mapped_column(
        Float, nullable=False, default=0.0, comment="Overtime points (+0.5 per 30 min)"
    )

    # ── Audit ────────────────────────────────────────────────────────
    recorded_by: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id"),
        nullable=True,
        comment="Leader who performed the recognition (null = self)",
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    # ── Relationships ────────────────────────────────────────────────
    user: Mapped["User"] = relationship(
        "User",
        back_populates="attendances",
        foreign_keys=[user_id],
    )

    # ── Constraints & Indexes ────────────────────────────────────────
    __table_args__ = (
        UniqueConstraint("user_id", "attendance_date", name="uq_user_date"),
        Index("ix_attendances_date", "attendance_date"),
        Index("ix_attendances_user_date", "user_id", "attendance_date"),
    )

    def __repr__(self) -> str:
        return (
            f"<Attendance {self.attendance_date} "
            f"user={self.user_id} status={self.status.value}>"
        )


# Resolve forward reference
from app.models.user import User  # noqa: E402, F401
