"""
Application-wide configuration.

* **Environment-dependent** values (DB URL, secrets) are loaded from ``.env``
  via ``pydantic-settings``.
* **Business-rule constants** (schedule times, OT rules, face-recognition
  params) are hardcoded — they are not environment-specific.
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


# ═════════════════════════════════════════════════════════════════════
# Environment-dependent settings
# ═════════════════════════════════════════════════════════════════════
class Settings(BaseSettings):
    """Values that may change per deployment."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )

    # ── Application ──────────────────────────────────────────────────
    APP_NAME: str = "Real-Time Attendance System"
    DEBUG: bool = False

    # ── Database (PostgreSQL + pgvector) ─────────────────────────────
    DATABASE_URL: str = Field(
        default="postgresql+asyncpg://postgres:postgres@localhost:5432/attendance_db",
        description="Async database connection string",
    )

    # ── JWT / Auth ───────────────────────────────────────────────────
    SECRET_KEY: str = "change-me-in-production"
    ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 8  # 8-hour shift


settings = Settings()


# ═════════════════════════════════════════════════════════════════════
# Business-rule constants
# ═════════════════════════════════════════════════════════════════════

# ── Attendance Schedule (WIB - Western Indonesian Time, UTC+7) ──────
TIMEZONE: str = "Asia/Jakarta"
SCHEDULE_IN: str = "07:30"
SCHEDULE_OUT: str = "16:30"
LATE_THRESHOLD: str = "08:00"
HALF_DAY_OUT_BEFORE: str = "15:00"

# ── Overtime ─────────────────────────────────────────────────────────
OT_INTERVAL_MINUTES: int = 30
OT_POINTS_PER_INTERVAL: float = 0.5

# ── Face Recognition ────────────────────────────────────────────────
FACE_SIMILARITY_THRESHOLD: float = 0.45
DATASET_DIR: str = "data/dataset"
EMBEDDINGS_DIR: str = "data/embeddings"
INSIGHTFACE_MODEL: str = "buffalo_l"
