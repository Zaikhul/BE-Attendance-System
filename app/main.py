"""
FastAPI application entry point.

Mounts all HTTP routers and the WebSocket stream endpoint.
Loads the face-embedding cache at startup.
"""

from __future__ import annotations

import logging

from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import attendance as attendance_routes
from app.api import auth as auth_routes
from app.api import employee as employee_routes
from app.api import training as training_routes
from app.services.face_service import load_embedding_cache
from app.websocket.stream import stream_handler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Startup / shutdown lifecycle events."""
    # ── Startup ─────────────────────────────────────────────────────
    count = load_embedding_cache()
    logger.info("Application started — %d embedding(s) cached.", count)
    yield
    # ── Shutdown ────────────────────────────────────────────────────
    logger.info("Application shutting down.")


app = FastAPI(
    title="Real-Time Attendance System",
    description=(
        "Real-time attendance system using Face Recognition (InsightFace) "
        "with WebSocket streaming and PostgreSQL + pgvector."
    ),
    version="0.1.0",
    lifespan=lifespan,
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
    return {"status": "ok", "service": "Real-Time Attendance System"}
