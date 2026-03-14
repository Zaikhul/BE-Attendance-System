"""
Import all models here so that Alembic ``env.py`` can discover them
via ``Base.metadata``.
"""

from app.models.user import Base  # noqa: F401
from app.models.user import User  # noqa: F401
from app.models.attendance import Attendance  # noqa: F401
