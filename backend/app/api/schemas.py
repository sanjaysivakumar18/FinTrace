"""Pydantic request and response schemas for FraudMind FastAPI endpoints."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    timestamp: str


class SystemStatusResponse(BaseModel):
    status: str
    service: str
    version: str
    environment: str
    timestamp: str
    registered_adapters: list[str]
    dataset_count: int
    available_models: list[str]
    active_jobs: int
    total_jobs: int
    max_upload_bytes: int
    local_only_no_external_ai: bool = True
    security_note: str = (
        "Development backend without authentication/RBAC/rate-limiting. "
        "Do not expose publicly without production security controls."
    )


class DatasetUploadResponse(BaseModel):
    dataset_id: str
    original_filename: str
    stored_format: str
    size_bytes: int
    sha256: str
    created_at_utc: str
    inspection_report: dict[str, Any]


class DatasetSummaryResponse(BaseModel):
    dataset_id: str
    original_filename: str
    stored_format: str
    size_bytes: int
    created_at_utc: str
    has_validation: bool
    has_analysis: bool
    analysis_dataset_name: str | None = None
    recommended_mode: str | None = None


class DatasetValidateRequest(BaseModel):
    adapter_name: str | None = None
    mapping_config: dict[str, Any] | None = None
    nrows: int | None = Field(default=None, gt=0)
    auto_train: bool = False


class DatasetAnalyzeRequest(BaseModel):
    adapter_name: str | None = None
    mapping_config: dict[str, Any] | None = None
    model_run_path: str | None = Field(
        default=None,
        description="Relative path under models/ (e.g. 'paysim/bounded_200k_no_ratio').",
    )
    auto_train_if_missing: bool = False
    nrows: int | None = Field(default=None, gt=0)
    max_investigation_rows: int = Field(default=50, ge=1, le=500)
    max_graph_nodes: int = Field(default=25_000, ge=10, le=100_000)
    max_graph_edges: int = Field(default=50_000, ge=10, le=200_000)
    max_cycle_depth: int = Field(default=4, ge=2, le=6)
    max_cycles_found: int = Field(default=50, ge=0, le=200)


class JobAcceptedResponse(BaseModel):
    job_id: str
    dataset_id: str
    status: Literal["queued", "running", "completed", "failed"]
    status_url: str


class JobStatusResponse(BaseModel):
    job_id: str
    dataset_id: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at_utc: str
    started_at_utc: str | None = None
    completed_at_utc: str | None = None
    runtime_seconds: float | None = None
    peak_rss_mb: float | None = None
    slice_row_count: int | None = None
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)
    summary: dict[str, Any] | None = None


class PredictRequest(BaseModel):
    model_run_path: str = Field(
        ...,
        description="Relative path under models/ (e.g. 'paysim/bounded_200k_no_ratio').",
    )
    max_rows: int = Field(default=100, ge=1, le=2000)
    currency: str | None = None
    amount_unit: str | None = None


class PredictResponse(BaseModel):
    dataset_id: str
    model_run_path: str
    model_name: str
    mode: str
    row_count: int
    warnings: list[str]
    predictions: list[dict[str, Any]]


class TrainModelRequest(BaseModel):
    mode: Literal["auto", "supervised", "unsupervised"] = "auto"
    calibration_method: Literal["none", "sigmoid", "isotonic"] = "none"
    max_train_rows: int | None = Field(default=50_000, gt=10)


class TrainModelResponse(BaseModel):
    dataset_id: str
    model_run_path: str
    training_mode: str
    selected_model_name: str
    feature_count: int
    runtime_seconds: float
    test_metrics: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class GraphSummaryResponse(BaseModel):
    dataset_id: str
    graph_available: bool
    reason: str | None = None
    summary: dict[str, Any] | None = None
    groups: list[dict[str, Any]] = Field(default_factory=list)


class AccountInvestigationResponse(BaseModel):
    dataset_id: str
    account_id: str
    graph_available: bool
    account_features: dict[str, Any] | None = None
    indicators: list[dict[str, Any]] = Field(default_factory=list)
    neighborhood: dict[str, Any] | None = None


class GraphNetworkResponse(BaseModel):
    dataset_id: str
    graph_available: bool
    reason: str | None = None
    total_accounts_full: int = 0
    total_edges_full: int = 0
    returned_node_count: int = 0
    returned_edge_count: int = 0
    truncated: bool = False
    default_currency: str | None = None
    amount_unit: str | None = None
    available_transaction_types: list[str] = Field(default_factory=list)
    amount_range: dict[str, float] = Field(default_factory=dict)
    groups: list[dict[str, Any]] = Field(default_factory=list)
    nodes: list[dict[str, Any]] = Field(default_factory=list)
    edges: list[dict[str, Any]] = Field(default_factory=list)


class PaginatedInvestigationsResponse(BaseModel):
    dataset_id: str
    total: int
    offset: int
    limit: int
    items: list[dict[str, Any]]


class DashboardSummaryResponse(BaseModel):
    dataset_id: str
    dataset_name: str
    recommended_mode: str
    analysis_mode: str | None = None
    slice_row_count: int
    total_investigated_rows: int
    unscored_row_count: int = 0
    ml_available: bool = False
    ml_mode: str = "unavailable"
    ml_model_name: str | None
    ml_flagged_count: int
    graph_available: bool
    graph_flagged_count: int = 0
    model_registry: dict[str, Any] | None = None
    graph_unavailable_reason: str | None = None
    graph_indicator_counts: dict[str, int]
    graph_group_count: int
    risk_band_counts: dict[str, int]
    warnings: list[str]
    score_disclaimer: str


class AssistantStatusResponse(BaseModel):
    ollama_available: bool
    ollama_base_url: str
    configured_model: str
    installed_models: list[str]
    recommended_model: str
    recommended_setup_note: str
    local_only_no_external_ai: bool = True


class AssistantQueryRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=1000)
    transaction_ref: str | None = Field(default=None, max_length=128)
    compare_transaction_ref: str | None = Field(default=None, max_length=128)
    account_id: str | None = Field(default=None, max_length=128)


class AssistantQueryResponse(BaseModel):
    query: str
    intent: str
    answer: str
    answer_source: str
    model_name: str | None = None
    ollama_available: bool
    evidence_refs: list[dict[str, Any]] = Field(default_factory=list)
    retrieved_evidence: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    privacy_notice: str
    score_disclaimer: str


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=256)


class LoginResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    username: str
    role: str
    expires_at: int


class AuthUserResponse(BaseModel):
    username: str
    role: str

