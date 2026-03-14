"""
Face service — real-time face detection and recognition.

Uses InsightFace for detection + embedding extraction and compares
against an **in-memory cache** of saved embeddings using cosine similarity.

Performance optimisations:
  - Embedding cache loaded once at startup via ``load_embedding_cache()``.
  - Cache refreshed on demand via ``sync_embeddings()`` (called after training).
  - Incoming frames downscaled to max 640x480 before detection.
"""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np

from app.core import config

logger = logging.getLogger(__name__)

# ── Module-level state ──────────────────────────────────────────────
_face_app = None
_embedding_cache: dict[str, np.ndarray] = {}


def _get_face_app():
    """Load the InsightFace model once and cache."""
    global _face_app
    if _face_app is None:
        import insightface

        _face_app = insightface.app.FaceAnalysis(
            name=config.INSIGHTFACE_MODEL,
            providers=["CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace model '%s' loaded for recognition.", config.INSIGHTFACE_MODEL)
    return _face_app


# ── Embedding cache management ──────────────────────────────────────

def load_embedding_cache() -> int:
    """
    Load all ``.npy`` embeddings from disk into the in-memory cache.

    Called once at application startup.  Returns the number of
    embeddings loaded.
    """
    global _embedding_cache
    emb_dir = Path(config.EMBEDDINGS_DIR)
    if not emb_dir.exists():
        _embedding_cache = {}
        return 0

    new_cache: dict[str, np.ndarray] = {}
    for npy_file in emb_dir.glob("*.npy"):
        emp_id = npy_file.stem
        new_cache[emp_id] = np.load(str(npy_file))

    _embedding_cache = new_cache
    logger.info("Embedding cache loaded: %d employee(s).", len(_embedding_cache))
    return len(_embedding_cache)


def sync_embeddings() -> int:
    """
    Reload the embedding cache from disk.

    Called after training completes to pick up newly generated
    embeddings without requiring a server restart.
    """
    return load_embedding_cache()


# ── Frame preprocessing ─────────────────────────────────────────────

MAX_FRAME_W = 640
MAX_FRAME_H = 480


def _downscale_frame(frame: np.ndarray) -> np.ndarray:
    """
    Resize *frame* so that it fits within ``MAX_FRAME_W × MAX_FRAME_H``
    while preserving aspect ratio.  Returns the original frame if it
    is already small enough.
    """
    h, w = frame.shape[:2]
    if w <= MAX_FRAME_W and h <= MAX_FRAME_H:
        return frame

    scale = min(MAX_FRAME_W / w, MAX_FRAME_H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)


# ── Recognition ─────────────────────────────────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def detect_and_recognise(frame: np.ndarray) -> list[dict]:
    """
    Run face detection on *frame* (BGR numpy array) and match each
    detected face against the **in-memory** embedding cache.

    The frame is downscaled to max 640×480 before processing.

    Returns a list of dicts::

        [
            {
                "employee_id": "emp_001" | None,
                "confidence": 0.87,
                "bbox": [x1, y1, x2, y2],
            },
            ...
        ]
    """
    face_app = _get_face_app()
    frame = _downscale_frame(frame)

    faces = face_app.get(frame)
    results: list[dict] = []

    for face in faces:
        embedding = face.embedding
        best_id: str | None = None
        best_score = -1.0

        for emp_id, saved_emb in _embedding_cache.items():
            score = _cosine_similarity(embedding, saved_emb)
            if score > best_score:
                best_score = score
                best_id = emp_id

        bbox = face.bbox.astype(int).tolist()

        if best_score >= config.FACE_SIMILARITY_THRESHOLD:
            results.append({
                "employee_id": best_id,
                "confidence": round(best_score, 4),
                "bbox": bbox,
            })
        else:
            results.append({
                "employee_id": None,
                "confidence": round(best_score, 4),
                "bbox": bbox,
            })

    return results
