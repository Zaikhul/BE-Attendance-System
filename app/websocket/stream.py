"""
WebSocket handler for real-time face recognition streaming.

Flow:
  1. Client connects via ``ws://<host>/ws/stream``.
  2. Client sends base64-encoded JPEG frames.
  3. Server decodes → detects faces → matches against embeddings.
  4. Server responds with JSON recognition results.
  5. On recognition, server records attendance (IN or OUT) in the DB.
"""

from __future__ import annotations

import base64
import logging
from datetime import date, datetime, timezone

import cv2
import numpy as np
from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy import select

from app.db.session import async_session_factory
from app.models.attendance import Attendance
from app.models.user import User
from app.services.attendance_logic import compute_attendance_status
from app.services.face_service import detect_and_recognise

logger = logging.getLogger(__name__)


def _decode_frame(data: str) -> np.ndarray | None:
    """Decode a base64-encoded JPEG into a BGR numpy array."""
    try:
        raw = base64.b64decode(data)
        arr = np.frombuffer(raw, dtype=np.uint8)
        return cv2.imdecode(arr, cv2.IMREAD_COLOR)
    except Exception:
        return None


async def _record_attendance(employee_id: str, recorded_by_id: str | None = None) -> dict:
    """
    Create or update the attendance row for *employee_id* today.

    * First recognition  → ``check_in``
    * Second recognition → ``check_out``  (+ status / OT recalculation)
    """
    async with async_session_factory() as session:
        # Resolve user
        result = await session.execute(
            select(User).where(User.employee_id == employee_id)
        )
        user = result.scalar_one_or_none()
        if not user:
            return {"event": "error", "detail": f"Unknown employee: {employee_id}"}

        today = date.today()
        result = await session.execute(
            select(Attendance).where(
                Attendance.user_id == user.id,
                Attendance.attendance_date == today,
            )
        )
        record = result.scalar_one_or_none()

        now = datetime.now(timezone.utc)

        if record is None:
            # ── First scan → Check-IN ───────────────────────────────
            status_val, day_val, ot = compute_attendance_status(now, None)
            record = Attendance(
                user_id=user.id,
                attendance_date=today,
                check_in=now,
                status=status_val,
                day_value=day_val,
                ot_points=ot,
                recorded_by=recorded_by_id,
            )
            session.add(record)
            await session.commit()
            return {
                "event": "check_in",
                "employee_id": employee_id,
                "full_name": user.full_name,
                "time": now.isoformat(),
                "status": status_val,
            }

        elif record.check_out is None:
            # ── Second scan → Check-OUT ─────────────────────────────
            record.check_out = now
            status_val, day_val, ot = compute_attendance_status(record.check_in, now)
            record.status = status_val
            record.day_value = day_val
            record.ot_points = ot
            await session.commit()
            return {
                "event": "check_out",
                "employee_id": employee_id,
                "full_name": user.full_name,
                "time": now.isoformat(),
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


async def stream_handler(websocket: WebSocket):
    """
    Main WebSocket endpoint handler.

    Expects messages of the form:
        ``{"frame": "<base64-jpeg>"}``

    Responds with recognition results or attendance events.
    """
    await websocket.accept()
    logger.info("WebSocket client connected: %s", websocket.client)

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
                    att_event = await _record_attendance(r["employee_id"])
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
