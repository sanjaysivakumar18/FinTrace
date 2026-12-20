"""Protected ML fraud prediction endpoint delegating directly to FraudPredictor."""

from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import get_current_user, get_workspace
from app.api.schemas import (
    PredictRequest,
    PredictResponse,
    TrainModelRequest,
    TrainModelResponse,
)
from app.security.auth import AuthUser
from app.services.workspace_service import WorkspaceService

router = APIRouter()


@router.get(
    "/datasets/{dataset_id}/monitoring",
    summary="Get ML model monitoring, evaluation history, and feature drift indicators",
)
def model_monitoring(
    dataset_id: str,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> dict[str, Any]:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    return workspace.get_model_monitoring(dataset_id)


@router.post(
    "/datasets/{dataset_id}/train",
    response_model=TrainModelResponse,
    summary="Train a compatible ML fraud/anomaly model for this dataset",
)
def train_dataset_model(
    dataset_id: str,
    body: TrainModelRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> TrainModelResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    result = workspace.train_dataset_model(
        dataset_id,
        mode=body.mode,
        calibration_method=body.calibration_method,
        max_train_rows=body.max_train_rows,
    )
    return TrainModelResponse(**result)


@router.post(
    "/datasets/{dataset_id}/predict",
    response_model=PredictResponse,
    summary="Run ML predictions on an analyzed dataset using a saved model bundle",
)
def predict_dataset(
    dataset_id: str,
    body: PredictRequest,
    workspace: WorkspaceService = Depends(get_workspace),
    user: AuthUser = Depends(get_current_user),
) -> PredictResponse:
    workspace.assert_dataset_access(dataset_id, user.username, user.role)
    result = workspace.predict_dataset(
        dataset_id,
        model_run_path=body.model_run_path,
        max_rows=body.max_rows,
        currency=body.currency,
        amount_unit=body.amount_unit,
    )
    return PredictResponse(**result)
