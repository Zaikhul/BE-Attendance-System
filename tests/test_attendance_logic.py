"""
Unit tests for attendance business logic.

Covers:
  - is_late() — before / after 08:00 WIB
  - is_half_day() — boundary conditions
  - calculate_ot_points() — early IN, late OUT, combined
  - Half-day employees get 0 OT
  - validate_same_wib_date() — same day pass, cross-day raise
  - compute_attendance_status() — full integration
"""

from __future__ import annotations

from datetime import datetime, timezone

import pytest
from zoneinfo import ZoneInfo

from app.services.attendance_logic import (
    calculate_ot_points,
    compute_attendance_status,
    is_half_day,
    is_late,
    validate_same_wib_date,
)

WIB = ZoneInfo("Asia/Jakarta")


def _wib(hour: int, minute: int = 0, day: int = 15, month: int = 3, year: int = 2026) -> datetime:
    """Create a WIB-aware datetime for testing."""
    return datetime(year, month, day, hour, minute, tzinfo=WIB)


# ── is_late ──────────────────────────────────────────────────────────

class TestIsLate:
    def test_on_time(self):
        assert is_late(_wib(7, 30)) is False

    def test_exactly_at_threshold(self):
        # 08:00 is NOT late (> 08:00 required)
        assert is_late(_wib(8, 0)) is False

    def test_one_minute_late(self):
        assert is_late(_wib(8, 1)) is True

    def test_very_early(self):
        assert is_late(_wib(6, 0)) is False


# ── is_half_day ──────────────────────────────────────────────────────

class TestIsHalfDay:
    def test_late_in_early_out(self):
        # IN 08:01, OUT 14:59 → half day
        assert is_half_day(_wib(8, 1), _wib(14, 59)) is True

    def test_late_in_normal_out(self):
        # IN 08:01, OUT 15:00 → NOT half day (OUT not < 15:00)
        assert is_half_day(_wib(8, 1), _wib(15, 0)) is False

    def test_normal_in_early_out(self):
        # IN 07:30, OUT 14:00 → NOT half day (IN not > 08:00)
        assert is_half_day(_wib(7, 30), _wib(14, 0)) is False


# ── calculate_ot_points ──────────────────────────────────────────────

class TestOTPoints:
    def test_normal_shift_no_ot(self):
        # IN 07:30, OUT 16:30 → 0 extra minutes → 0 OT
        assert calculate_ot_points(_wib(7, 30), _wib(16, 30)) == 0.0

    def test_early_in_30min(self):
        # IN 07:00 (30 min early) → 1 interval → 0.5 pts
        assert calculate_ot_points(_wib(7, 0), _wib(16, 30)) == 0.5

    def test_late_out_60min(self):
        # OUT 17:30 (60 min late) → 2 intervals → 1.0 pts
        assert calculate_ot_points(_wib(7, 30), _wib(17, 30)) == 1.0

    def test_combined_ot(self):
        # IN 07:00 (30 min early) + OUT 17:00 (30 min late) → 2 intervals → 1.0
        assert calculate_ot_points(_wib(7, 0), _wib(17, 0)) == 1.0

    def test_partial_interval(self):
        # IN 07:10 (20 min early) + OUT 16:30 (0 late) → 0 intervals → 0.0
        assert calculate_ot_points(_wib(7, 10), _wib(16, 30)) == 0.0


# ── validate_same_wib_date ───────────────────────────────────────────

class TestDateBoundary:
    def test_same_day_passes(self):
        validate_same_wib_date(_wib(7, 30, day=15), _wib(17, 0, day=15))

    def test_cross_day_raises(self):
        with pytest.raises(ValueError, match="crosses calendar boundary"):
            validate_same_wib_date(_wib(7, 30, day=15), _wib(7, 30, day=16))


# ── compute_attendance_status (integration) ──────────────────────────

class TestComputeStatus:
    def test_present_normal(self):
        status, day, ot = compute_attendance_status(_wib(7, 30), _wib(16, 30))
        assert status == "present"
        assert day == 1.0
        assert ot == 0.0

    def test_late_status(self):
        status, day, ot = compute_attendance_status(_wib(9, 0), _wib(17, 0))
        assert status == "late"
        assert day == 1.0

    def test_half_day_blocks_ot(self):
        # IN 09:00 (late), OUT 14:00 (before 15:00) → half_day, OT = 0.0
        status, day, ot = compute_attendance_status(_wib(9, 0), _wib(14, 0))
        assert status == "half_day"
        assert day == 0.5
        assert ot == 0.0  # ← critical: half-day blocks OT

    def test_check_in_only(self):
        status, day, ot = compute_attendance_status(_wib(7, 30), None)
        assert status == "present"
        assert day == 1.0
        assert ot == 0.0

    def test_check_in_late_no_checkout(self):
        status, day, ot = compute_attendance_status(_wib(9, 0), None)
        assert status == "late"
        assert day == 1.0
        assert ot == 0.0

    def test_present_with_ot(self):
        # IN 06:30 (60 min early) + OUT 17:30 (60 min late) → 4 intervals → 2.0
        status, day, ot = compute_attendance_status(_wib(6, 30), _wib(17, 30))
        assert status == "present"
        assert day == 1.0
        assert ot == 2.0

    def test_cross_day_raises(self):
        with pytest.raises(ValueError):
            compute_attendance_status(_wib(7, 30, day=15), _wib(7, 30, day=16))
