"""
Training endpoint — trigger embedding generation for employees.

Protected by ``require_admin``.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.core.dependencies import require_admin
from app.models.user import User
from app.schemas.schemas import TrainingResult
from app.services import trainer_service

router = APIRouter(prefix="/training", tags=["Training"])


@router.post("/train/{employee_id}", response_model=TrainingResult)
async def train_single(
    employee_id: str,
    _caller: User = Depends(require_admin),
):
    """
    Process images from ``data/dataset/<employee_id>/`` and generate
    the face embedding ``.npy`` file. Admin only.
    """
    result = await trainer_service.train_employee(employee_id)
    return TrainingResult(**result)


@router.post("/train-all", response_model=list[TrainingResult])
async def train_all(
    _caller: User = Depends(require_admin),
):
    """
    Batch-train embeddings for every employee folder in
    ``data/dataset/``. Admin only.
    """
    results = await trainer_service.train_all()
    return [TrainingResult(**r) for r in results]
