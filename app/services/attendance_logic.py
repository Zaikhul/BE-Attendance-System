"""
Attendance business logic — exact rules from Memory.md §3.

Schedule (WIB / UTC+7):
    IN  = 07:30    OUT = 16:30
    LATE threshold  = 08:00
    HALF-DAY        = IN > 08:00 AND OUT < 15:00  → day_value 0.5
    OT              = +0.5 pts per 30 min (early IN or late OUT)
"""

from __future__ import annotations

import math
from datetime import datetime, time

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


def _to_wib(dt: datetime) -> datetime:
    """Convert any aware datetime to WIB."""
    return dt.astimezone(WIB)


def _time_diff_minutes(earlier: time, later: time) -> float:
    """Return the positive difference in minutes between two time objects."""
    e = earlier.hour * 60 + earlier.minute
    l = later.hour * 60 + later.minute
    return max(l - e, 0)


# ── Public API ───────────────────────────────────────────────────────

def is_late(check_in: datetime) -> bool:
    """``True`` if the employee checked in after 08:00 WIB."""
    return _to_wib(check_in).time() > LATE_THRESHOLD


def is_half_day(check_in: datetime, check_out: datetime) -> bool:
    """
    ``True`` if IN > 08:00 **and** OUT < 15:00.

    When this is the case ``day_value`` should be set to ``0.5``.
    """
    in_wib = _to_wib(check_in).time()
    out_wib = _to_wib(check_out).time()
    return in_wib > LATE_THRESHOLD and out_wib < HALF_DAY_OUT


def calculate_ot_points(check_in: datetime, check_out: datetime) -> float:
    """
    Calculate overtime points.

    * Early IN  (before 07:30) → accumulate minutes
    * Late  OUT (after  16:30) → accumulate minutes
    * Every 30-min block = +0.5 points  (floor, not rounded)
    """
    in_wib = _to_wib(check_in).time()
    out_wib = _to_wib(check_out).time()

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
        ``("half_day", 0.5, ot)``

    If *check_out* is ``None`` (not yet clocked out), OT is ``0.0``
    and half-day cannot be determined — defaults to ``present`` or ``late``.
    """
    ot = 0.0
    day = 1.0
    status = "present"

    if is_late(check_in):
        status = "late"

    if check_out is not None:
        ot = calculate_ot_points(check_in, check_out)
        if is_half_day(check_in, check_out):
            status = "half_day"
            day = 0.5

    return status, day, ot
