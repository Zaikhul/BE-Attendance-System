"""
WebSocket handler for real-time face recognition streaming.

Hybrid approach: backend performs detection/recognition and returns
**JSON coordinates + identity** — no image encoding or drawing is done
server-side. The frontend renders bounding boxes using the returned data.

Response payload per frame::

    {
        "status": "success" | "unknown" | "no_face" | "error",
        "name": "Employee Name" | "Unknown" | null,
        "box": {"x": int, "y": int, "w": int, "h": int} | null,
        "attendance_status": "ON_TIME" | "LATE" | "HALF_DAY" | null
    }

Security:
  - JWT validated during handshake via ``?token=`` query param.
  - Only Admin / Leader roles are accepted.

Integrity:
  - ``SELECT ... FOR UPDATE`` prevents duplicate check-in.
  - All dates computed in WIB timezone.
"""

from __future__ import annotations

import base64
import logging
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy import select
from zoneinfo import ZoneInfo

from app.core import config
from app.core.dependencies import authenticate_ws_token
from app.db.session import async_session_factory
from app.models.attendance import Attendance
from app.models.user import User
from app.services.attendance_logic import compute_attendance_status, validate_same_wib_date
from app.services.face_service import detect_and_recognise

logger = logging.getLogger(__name__)

WIB = ZoneInfo(config.TIMEZONE)

# Map internal status values to the API response labels
_STATUS_LABEL = {
    "present": "ON_TIME",
    "late": "LATE",
    "half_day": "HALF_DAY",
}


# ── Frame decoding ──────────────────────────────────────────────────

def _decode_frame(data: str) -> np.ndarray | None:
    """Decode a base64-encoded JPEG into a BGR numpy array."""
    try:
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


# ── Attendance recording ────────────────────────────────────────────

async def _record_attendance(
    employee_id: str,
    recorded_by_id: str | None = None,
) -> dict:
    """
    Create or update the attendance row for *employee_id* today (WIB).

    Returns a dict with ``event`` and ``attendance_status`` (label).
    """
    async with async_session_factory() as session:
        async with session.begin():
            result = await session.execute(
                select(User).where(User.employee_id == employee_id)
            )
            user = result.scalar_one_or_none()
            if not user:
                return {"event": "error", "attendance_status": None}

            now_utc = datetime.now(timezone.utc)
            today_wib = now_utc.astimezone(WIB).date()

            result = await session.execute(
                select(Attendance)
                .where(
                    Attendance.user_id == user.id,
                    Attendance.attendance_date == today_wib,
                )
                .with_for_update()
            )
            record = result.scalar_one_or_none()

            if record is None:
                # First scan → Check-IN
                status_val, day_val, ot = compute_attendance_status(now_utc, None)
                record = Attendance(
                    user_id=user.id,
                    attendance_date=today_wib,
                    check_in=now_utc,
                    status=status_val,
                    day_value=day_val,
                    ot_points=ot,
                    recorded_by=recorded_by_id,
                )
                session.add(record)
                return {
                    "event": "check_in",
                    "attendance_status": _STATUS_LABEL.get(status_val),
                }

            elif record.check_out is None:
                # Second scan → Check-OUT
                try:
                    validate_same_wib_date(record.check_in, now_utc)
                except ValueError:
                    return {"event": "error", "attendance_status": None}

                record.check_out = now_utc
                status_val, day_val, ot = compute_attendance_status(
                    record.check_in, now_utc
                )
                record.status = status_val
                record.day_value = day_val
                record.ot_points = ot
                return {
                    "event": "check_out",
                    "attendance_status": _STATUS_LABEL.get(status_val),
                }

            else:
                return {
                    "event": "already_recorded",
                    "attendance_status": _STATUS_LABEL.get(record.status)
                    if isinstance(record.status, str)
                    else _STATUS_LABEL.get(record.status.value),
                }


# ── WebSocket endpoint ──────────────────────────────────────────────

async def stream_handler(websocket: WebSocket):
    """
    Main WebSocket endpoint handler.

    **Handshake**: ``ws://host/ws/stream?token=<JWT>``

    **Client sends** (JSON)::

        {"frame": "<base64-jpeg>"}

    **Server responds** (JSON)::

        {
            "status": "success",
            "name": "Zaikhul Sulthon S",
            "box": {"x": 120, "y": 45, "w": 180, "h": 210},
            "attendance_status": "ON_TIME"
        }
    """
    # ── JWT authentication ──────────────────────────────────────────
    token = websocket.query_params.get("token")
    if not token:
        await websocket.close(code=1008, reason="Missing authentication token")
        return

    async with async_session_factory() as db_session:
        caller = await authenticate_ws_token(token, db_session)

    if caller is None:
        await websocket.close(code=1008, reason="Invalid or unauthorized token")
        return

    await websocket.accept()
    caller_id = str(caller.id)
    logger.info(
        "WebSocket client connected: %s (user=%s, role=%s)",
        websocket.client,
        caller.employee_id,
        caller.role.value,
    )

    try:
        while True:
            data = await websocket.receive_json()
            frame_b64 = data.get("frame")

            if not frame_b64:
                await websocket.send_json({
                    "status": "error",
                    "name": None,
                    "box": None,
                    "attendance_status": None,
                })
                continue

            frame = _decode_frame(frame_b64)
            if frame is None:
                await websocket.send_json({
                    "status": "error",
                    "name": None,
                    "box": None,
                    "attendance_status": None,
                })
                continue

            # ── Detection + Recognition ─────────────────────────────
            results = detect_and_recognise(frame)

            if not results:
                await websocket.send_json({
                    "status": "no_face",
                    "name": None,
                    "box": None,
                    "attendance_status": None,
                })
                continue

            # Take the first (largest/most prominent) face
            face = results[0]

            if not face["matched"]:
                await websocket.send_json({
                    "status": "unknown",
                    "name": "Unknown",
                    "box": face["box"],
                    "attendance_status": None,
                })
                continue

            # ── Record attendance for the recognised face ───────────
            # Use folder_key to look up DB employee_id
            att = await _record_attendance(
                face["folder_key"],
                recorded_by_id=caller_id,
            )

            await websocket.send_json({
                "status": "success",
                "name": face["name"],
                "box": face["box"],
                "attendance_status": att.get("attendance_status"),
            })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected: %s", websocket.client)
    except Exception as exc:
        logger.exception("WebSocket error: %s", exc)
        await websocket.close(code=1011, reason="Internal error")
