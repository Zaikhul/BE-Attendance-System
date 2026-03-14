"""
Face service — real-time face detection and recognition.

Uses InsightFace for detection + embedding extraction and compares
against saved ``.npy`` embeddings using cosine similarity.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.core import config

logger = logging.getLogger(__name__)

# Lazy-loaded InsightFace app (shared with trainer_service)
_face_app = None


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


def _load_embeddings() -> dict[str, np.ndarray]:
    """
    Load all saved ``.npy`` embeddings from the embeddings directory.

    Returns ``{employee_id: embedding_vector}``.
    """
    emb_dir = Path(config.EMBEDDINGS_DIR)
    if not emb_dir.exists():
        return {}

    db: dict[str, np.ndarray] = {}
    for npy_file in emb_dir.glob("*.npy"):
        emp_id = npy_file.stem
        db[emp_id] = np.load(str(npy_file))

    return db


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


def detect_and_recognise(frame: np.ndarray) -> list[dict]:
    """
    Run face detection on *frame* (BGR numpy array) and match each
    detected face against the embedding database.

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
    embedding_db = _load_embeddings()

    faces = face_app.get(frame)
    results: list[dict] = []

    for face in faces:
        embedding = face.embedding
        best_id: str | None = None
        best_score = -1.0

        for emp_id, saved_emb in embedding_db.items():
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
