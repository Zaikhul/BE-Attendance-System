"""
Trainer service — processes images from ``data/dataset/<employee_id>/``
into 512-dimensional face embeddings and persists them as ``.npy`` files
in ``data/embeddings/``.

Each employee folder should contain multiple face photos.  The service
computes the mean embedding across all valid faces and stores it.
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from app.services import face_service

from app.core import config

logger = logging.getLogger(__name__)

# Lazy-loaded InsightFace app instance
_face_app = None


def _get_face_app():
    """Load the InsightFace model once and cache."""
    global _face_app
    if _face_app is None:
        import insightface  # heavy import — done lazily

        _face_app = insightface.app.FaceAnalysis(
            name=config.INSIGHTFACE_MODEL,
            providers=["CPUExecutionProvider"],
        )
        _face_app.prepare(ctx_id=0, det_size=(640, 640))
        logger.info("InsightFace model '%s' loaded.", config.INSIGHTFACE_MODEL)
    return _face_app


def _read_image(path: Path) -> np.ndarray | None:
    """Read an image via OpenCV; returns BGR numpy array or ``None``."""
    import cv2

    img = cv2.imread(str(path))
    if img is None:
        logger.warning("Could not read image: %s", path)
    return img


async def train_employee(employee_id: str) -> dict:
    """
    Process all images for *employee_id* and generate a mean embedding.

    Returns a dict with ``employee_id``, ``images_processed``,
    ``embedding_saved``, and a ``message``.
    """
    dataset_dir = Path(config.DATASET_DIR) / employee_id
    embeddings_dir = Path(config.EMBEDDINGS_DIR)
    embeddings_dir.mkdir(parents=True, exist_ok=True)

    if not dataset_dir.exists():
        return {
            "employee_id": employee_id,
            "images_processed": 0,
            "embedding_saved": False,
            "message": f"Dataset folder not found: {dataset_dir}",
        }

    face_app = _get_face_app()
    embeddings: list[np.ndarray] = []

    image_files = [
        f
        for f in dataset_dir.iterdir()
        if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
    ]

    for img_path in image_files:
        img = _read_image(img_path)
        if img is None:
            continue

        faces = face_app.get(img)
        if faces:
            # Take the largest face (highest area) in case of multiple
            best = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
            embeddings.append(best.embedding)
        else:
            logger.warning("No face detected in %s", img_path)

    if not embeddings:
        return {
            "employee_id": employee_id,
            "images_processed": len(image_files),
            "embedding_saved": False,
            "message": "No valid face detected in any image.",
        }

    mean_embedding = np.mean(embeddings, axis=0)
    # L2-normalise for cosine similarity
    mean_embedding = mean_embedding / np.linalg.norm(mean_embedding)

    out_path = embeddings_dir / f"{employee_id}.npy"
    np.save(str(out_path), mean_embedding)
    logger.info("Saved embedding for %s (%d faces) → %s", employee_id, len(embeddings), out_path)

    # Sync the in-memory cache so new embedding is available immediately
    face_service.sync_embeddings()

    return {
        "employee_id": employee_id,
        "images_processed": len(image_files),
        "embedding_saved": True,
        "message": f"Embedding generated from {len(embeddings)} face(s).",
    }


async def train_all() -> list[dict]:
    """
    Iterate over every sub-folder in ``data/dataset/`` and generate
    embeddings for all employees.
    """
    dataset_root = Path(config.DATASET_DIR)
    if not dataset_root.exists():
        return []

    results: list[dict] = []
    for folder in sorted(dataset_root.iterdir()):
        if folder.is_dir():
            result = await train_employee(folder.name)
            results.append(result)

    return results
