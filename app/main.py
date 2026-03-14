"""
FastAPI application entry point.

Mounts all HTTP routers and the WebSocket stream endpoint.
"""

from __future__ import annotations

import logging

from fastapi import FastAPI

from app.api import attendance as attendance_routes
from app.api import auth as auth_routes
from app.api import employee as employee_routes
from app.api import training as training_routes
from app.websocket.stream import stream_handler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

app = FastAPI(
    title="AI Real-Time Attendance System",
    description=(
        "Real-time attendance system using Face Recognition (InsightFace) "
        "with WebSocket streaming and PostgreSQL + pgvector."
    ),
    version="0.1.0",
)

# ── HTTP Routers (API v1) ───────────────────────────────────────────
app.include_router(auth_routes.router, prefix="/api/v1")
app.include_router(employee_routes.router, prefix="/api/v1")
app.include_router(attendance_routes.router, prefix="/api/v1")
app.include_router(training_routes.router, prefix="/api/v1")

# ── WebSocket ────────────────────────────────────────────────────────
app.websocket("/ws/stream")(stream_handler)


@app.get("/", tags=["Health"])
async def health_check():
    """Simple health-check endpoint."""
    return {"status": "ok", "service": "AI Real-Time Attendance System"}
