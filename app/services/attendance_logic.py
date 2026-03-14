"""
Attendance business logic — exact rules from Memory.md §3.

Schedule (WIB / UTC+7):
    IN  = 07:30    OUT = 16:30
    LATE threshold  = 08:00
    HALF-DAY        = IN > 08:00 AND OUT < 15:00  → day_value 0.5
    OT              = +0.5 pts per 30 min (early IN or late OUT)
                      **0.0 if status is HALF_DAY**

Integrity rules:
    - All datetimes are normalised to WIB before evaluation.
    - Check-out must fall on the same WIB calendar date as check-in.
"""

from __future__ import annotations

import math
from datetime import datetime, time, timezone

from zoneinfo import ZoneInfo

from app.core import config

WIB = ZoneInfo(config.TIMEZONE)


def _parse_time(t: str) -> time:
    """Parse ``HH:MM`` string into a :class:`time` object."""
    h, m = map(int, t.split(":"))
    return time(h, m)


SCHEDULE_IN = _parse_time(config.SCHEDULE_IN)       # 07:30
SCHEDULE_OUT = _parse_time(config.SCHEDULE_OUT)      # 16:30
LATE_THRESHOLD = _parse_time(config.LATE_THRESHOLD)  # 08:00
HALF_DAY_OUT = _parse_time(config.HALF_DAY_OUT_BEFORE)  # 15:00


# ── Timezone helpers ─────────────────────────────────────────────────

def _ensure_wib(dt: datetime) -> datetime:
    """
    Convert *dt* to WIB.

    * **Aware** datetimes are converted via ``astimezone``.
    * **Naive** datetimes are assumed to be UTC and localised first.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(WIB)


def _time_diff_minutes(earlier: time, later: time) -> float:
    """Return the positive difference in minutes between two time objects."""
    e = earlier.hour * 60 + earlier.minute
    l_ = later.hour * 60 + later.minute
    return max(l_ - e, 0)


# ── Date boundary validation ────────────────────────────────────────

def validate_same_wib_date(check_in: datetime, check_out: datetime) -> None:
    """
    Raise ``ValueError`` if *check_out* falls on a different WIB
    calendar date than *check_in*.
    """
    in_date = _ensure_wib(check_in).date()
    out_date = _ensure_wib(check_out).date()
    if in_date != out_date:
        raise ValueError(
            f"Check-out date ({out_date}) crosses calendar boundary "
            f"from check-in date ({in_date}). Both must be the same WIB date."
        )


# ── Public API ───────────────────────────────────────────────────────

def is_late(check_in: datetime) -> bool:
    """``True`` if the employee checked in after 08:00 WIB."""
    return _ensure_wib(check_in).time() > LATE_THRESHOLD


def is_half_day(check_in: datetime, check_out: datetime) -> bool:
    """
    ``True`` if IN > 08:00 **and** OUT < 15:00.

    When this is the case ``day_value`` should be set to ``0.5``.
    """
    in_wib = _ensure_wib(check_in).time()
    out_wib = _ensure_wib(check_out).time()
    return in_wib > LATE_THRESHOLD and out_wib < HALF_DAY_OUT


def calculate_ot_points(check_in: datetime, check_out: datetime) -> float:
    """
    Calculate overtime points.

    * Early IN  (before 07:30) → accumulate minutes
    * Late  OUT (after  16:30) → accumulate minutes
    * Every 30-min block = +0.5 points  (floor, not rounded)
    """
    in_wib = _ensure_wib(check_in).time()
    out_wib = _ensure_wib(check_out).time()

    early_minutes = 0.0
    late_minutes = 0.0

    # Early IN: arrived before schedule_in
    if in_wib < SCHEDULE_IN:
        early_minutes = _time_diff_minutes(in_wib, SCHEDULE_IN)

    # Late OUT: left after schedule_out
    if out_wib > SCHEDULE_OUT:
        late_minutes = _time_diff_minutes(SCHEDULE_OUT, out_wib)

    total_extra = early_minutes + late_minutes
    intervals = math.floor(total_extra / config.OT_INTERVAL_MINUTES)

    return intervals * config.OT_POINTS_PER_INTERVAL


def compute_attendance_status(
    check_in: datetime,
    check_out: datetime | None,
) -> tuple[str, float, float]:
    """
    Derive ``(status, day_value, ot_points)`` from timestamps.

    Returns one of:
        ``("present", 1.0, ot)``
        ``("late",    1.0, ot)``
        ``("half_day", 0.5, 0.0)``   ← half-day employees get **zero** OT

    If *check_out* is ``None`` (not yet clocked out), OT is ``0.0``
    and half-day cannot be determined — defaults to ``present`` or ``late``.

    Raises ``ValueError`` if check-out crosses the WIB calendar boundary.
    """
    # Validate timezone
    check_in = _ensure_wib(check_in)

    ot = 0.0
    day = 1.0
    status = "present"

    if is_late(check_in):
        status = "late"

    if check_out is not None:
        check_out = _ensure_wib(check_out)
        validate_same_wib_date(check_in, check_out)

        if is_half_day(check_in, check_out):
            # HALF-DAY employees cannot receive OT points
            status = "half_day"
            day = 0.5
            ot = 0.0
        else:
            ot = calculate_ot_points(check_in, check_out)

    return status, day, ot
