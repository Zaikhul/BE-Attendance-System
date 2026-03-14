"""
WebSocket handler for real-time face recognition streaming.

Security:
  - JWT token validated during handshake via ``?token=`` query param.
  - Only Admin / Leader roles are accepted.

Performance:
  - Frames are downscaled in ``face_service`` before detection.
  - Embeddings are served from in-memory cache.

Integrity:
  - ``SELECT ... FOR UPDATE`` prevents duplicate check-in from
    concurrent frames.
  - All dates computed in WIB timezone.
  - Date-boundary validation on check-out.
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

    Uses ``SELECT ... FOR UPDATE`` to prevent race conditions from
    concurrent WebSocket frames creating duplicate check-in rows.
    """
    async with async_session_factory() as session:
        async with session.begin():
            # Resolve user
            result = await session.execute(
                select(User).where(User.employee_id == employee_id)
            )
            user = result.scalar_one_or_none()
            if not user:
                return {"event": "error", "detail": f"Unknown employee: {employee_id}"}

            # Today in WIB
            now_utc = datetime.now(timezone.utc)
            today_wib = now_utc.astimezone(WIB).date()

            # Lock the row to prevent concurrent duplicate INs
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
                # ── First scan → Check-IN ───────────────────────────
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
                # commit happens via session.begin() context manager
                return {
                    "event": "check_in",
                    "employee_id": employee_id,
                    "full_name": user.full_name,
                    "time": now_utc.isoformat(),
                    "status": status_val,
                }

            elif record.check_out is None:
                # ── Second scan → Check-OUT ─────────────────────────
                try:
                    validate_same_wib_date(record.check_in, now_utc)
                except ValueError as exc:
                    return {
                        "event": "error",
                        "employee_id": employee_id,
                        "detail": str(exc),
                    }

                record.check_out = now_utc
                status_val, day_val, ot = compute_attendance_status(
                    record.check_in, now_utc
                )
                record.status = status_val
                record.day_value = day_val
                record.ot_points = ot
                return {
                    "event": "check_out",
                    "employee_id": employee_id,
                    "full_name": user.full_name,
                    "time": now_utc.isoformat(),
                    "status": status_val,
                    "day_value": day_val,
                    "ot_points": ot,
                }

            else:
                return {
                    "event": "already_recorded",
                    "employee_id": employee_id,
                    "detail": "IN and OUT already recorded for today.",
                }


# ── WebSocket endpoint ──────────────────────────────────────────────

async def stream_handler(websocket: WebSocket):
    """
    Main WebSocket endpoint handler.

    **Handshake**: Client must provide ``?token=<JWT>`` as a query
    parameter.  The token is validated before the connection is
    accepted.

    **Messages** (JSON):
        ``{"frame": "<base64-jpeg>"}``

    **Responses** (JSON):
        Recognition results and/or attendance events.
    """
    # ── JWT authentication during handshake ─────────────────────────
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
                await websocket.send_json({"error": "No frame data"})
                continue

            frame = _decode_frame(frame_b64)
            if frame is None:
                await websocket.send_json({"error": "Invalid frame"})
                continue

            # ── Detection + Recognition ─────────────────────────────
            results = detect_and_recognise(frame)

            if not results:
                await websocket.send_json({"faces": [], "event": "no_face"})
                continue

            # ── Record attendance for each recognised face ──────────
            events: list[dict] = []
            for r in results:
                if r["employee_id"] is not None:
                    att_event = await _record_attendance(
                        r["employee_id"],
                        recorded_by_id=caller_id,
                    )
                    events.append(att_event)

            await websocket.send_json({
                "faces": results,
                "attendance_events": events,
            })

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected: %s", websocket.client)
    except Exception as exc:
        logger.exception("WebSocket error: %s", exc)
        await websocket.close(code=1011, reason="Internal error")
