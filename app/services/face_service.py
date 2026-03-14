"""
Face service — real-time face detection and recognition.

Uses InsightFace for detection + embedding extraction and compares
against an **in-memory cache** of saved embeddings using cosine similarity.

Identity is derived from the **dataset folder name** (e.g. ``Zaikhul Sulthon S``).

Performance optimisations:
  - Embedding cache loaded once at startup via ``load_embedding_cache()``.
  - Cache refreshed on demand via ``sync_embeddings()`` (called after training).
  - Incoming frames downscaled to max 640x480 before detection.
  - No image encoding or drawing on the backend — pure JSON response.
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
_name_cache: dict[str, str] = {}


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

    The **file stem** (which matches the dataset folder name) is used as
    the cache key.  The folder name itself becomes the display name
    (e.g. ``Zaikhul Sulthon S``).

    Called once at application startup.  Returns the number of
    embeddings loaded.
    """
    global _embedding_cache, _name_cache
    emb_dir = Path(config.EMBEDDINGS_DIR)
    if not emb_dir.exists():
        _embedding_cache = {}
        _name_cache = {}
        return 0

    new_emb: dict[str, np.ndarray] = {}
    new_names: dict[str, str] = {}

    for npy_file in emb_dir.glob("*.npy"):
        folder_key = npy_file.stem              # e.g. "Zaikhul Sulthon S"
        new_emb[folder_key] = np.load(str(npy_file))
        new_names[folder_key] = folder_key      # display name = folder name

    _embedding_cache = new_emb
    _name_cache = new_names
    logger.info("Embedding cache loaded: %d employee(s).", len(_embedding_cache))
    return len(_embedding_cache)


def sync_embeddings() -> int:
    """
    Reload the embedding cache from disk.

    Called after training completes to pick up newly generated
    embeddings without requiring a server restart.
    """
    return load_embedding_cache()


def get_display_name(folder_key: str) -> str:
    """Return the display name for a given folder key, or the key itself."""
    return _name_cache.get(folder_key, folder_key)


# ── Frame preprocessing ─────────────────────────────────────────────

MAX_FRAME_W = 640
MAX_FRAME_H = 480


def _downscale_frame(frame: np.ndarray) -> tuple[np.ndarray, float]:
    """
    Resize *frame* so that it fits within ``MAX_FRAME_W × MAX_FRAME_H``
    while preserving aspect ratio.

    Returns ``(resized_frame, scale_factor)``.
    Scale factor is ``1.0`` if no resize was needed.
    """
    h, w = frame.shape[:2]
    if w <= MAX_FRAME_W and h <= MAX_FRAME_H:
        return frame, 1.0

    scale = min(MAX_FRAME_W / w, MAX_FRAME_H / h)
    new_w = int(w * scale)
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA), scale


# ── Recognition ─────────────────────────────────────────────────────

def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def detect_and_recognise(frame: np.ndarray) -> list[dict]:
    """
    Run face detection on *frame* (BGR numpy array) and match each
    detected face against the **in-memory** embedding cache.

    The frame is downscaled to max 640×480 before processing.
    Bounding boxes are returned relative to the processed (downscaled)
    frame size in ``{x, y, w, h}`` format.

    Returns a list of dicts::

        [
            {
                "name": "Zaikhul Sulthon S" | "Unknown",
                "confidence": 0.87,
                "box": {"x": 120, "y": 45, "w": 180, "h": 210},
                "matched": True | False,
            },
            ...
        ]
    """
    face_app = _get_face_app()
    frame, _scale = _downscale_frame(frame)

    faces = face_app.get(frame)
    results: list[dict] = []

    for face in faces:
        embedding = face.embedding
        best_key: str | None = None
        best_score = -1.0

        for folder_key, saved_emb in _embedding_cache.items():
            score = _cosine_similarity(embedding, saved_emb)
            if score > best_score:
                best_score = score
                best_key = folder_key

        # Convert [x1, y1, x2, y2] → {x, y, w, h}
        bbox = face.bbox.astype(int)
        box = {
            "x": int(bbox[0]),
            "y": int(bbox[1]),
            "w": int(bbox[2] - bbox[0]),
            "h": int(bbox[3] - bbox[1]),
        }

        if best_score >= config.FACE_SIMILARITY_THRESHOLD and best_key is not None:
            results.append({
                "name": get_display_name(best_key),
                "folder_key": best_key,
                "confidence": round(best_score, 4),
                "box": box,
                "matched": True,
            })
        else:
            results.append({
                "name": "Unknown",
                "folder_key": None,
                "confidence": round(best_score, 4),
                "box": box,
                "matched": False,
            })

    return results
