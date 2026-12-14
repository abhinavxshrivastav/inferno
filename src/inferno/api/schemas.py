"""Request/response models.

These are the API contract: FastAPI validates against them and generates the OpenAPI
schema the frontend's types are written from.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from inferno.core.config import Constraints, EngineName, Precision, TrtProfileMode


class Schema(BaseModel):
    # `model_id` is a perfectly good field name; disable pydantic's namespace guard.
    model_config = ConfigDict(from_attributes=True, protected_namespaces=())


# --------------------------------------------------------------------------- models
class ModelCreate(Schema):
    zoo_name: str = Field(description="Name from `GET /zoo`")
    pretrained: bool = True


class ModelOut(Schema):
    id: str
    name: str
    source: str
    task: str
    input_name: str
    input_shape: list[int]
    dtype: str
    pretrained: bool
    size_bytes: int | None = None
    created_at: datetime


class ZooEntryOut(Schema):
    name: str
    task: str
    input_shape: list[int]
    description: str


# --------------------------------------------------------------------------- jobs
class BenchmarkCreate(Schema):
    model_id: str
    engines: list[EngineName] = [EngineName.PYTORCH, EngineName.ONNXRUNTIME, EngineName.TENSORRT]
    precisions: list[Precision] = [Precision.FP32, Precision.FP16]
    batch_sizes: list[int] = [1, 8, 16, 32]
    device: Literal["cuda", "cpu"] = "cuda"
    warmup_iters: int = 50
    warmup_seconds: float = 2.0
    iters: int = 300
    repeats: int = 3
    throughput_iters: int = 100
    cooldown_s: float = 0.0
    timeout_s: float = 1800.0
    seed: int = 0
    trt_profile_mode: TrtProfileMode = TrtProfileMode.PER_BATCH
    trt_workspace_mb: int = 2048
    shuffle: bool = True
    priority: int = 0
    constraints: Constraints = Constraints()


class Progress(Schema):
    total: int
    pending: int
    running: int
    succeeded: int
    failed: int


class JobOut(Schema):
    id: str
    model_id: str
    model_name: str | None = None
    status: str
    priority: int
    device: str | None = None
    progress: Progress
    worker_id: str | None = None
    error: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None


class JobCreated(Schema):
    job_id: str
    status: str
    run_count: int
    skipped: list[dict[str, Any]]


# --------------------------------------------------------------------------- runs
class RunOut(Schema):
    id: str
    job_id: str
    engine: str
    precision: str
    batch_size: int
    status: str
    build_time_ms: float | None = None
    cache_hit: bool | None = None
    latency_p50_ms: float | None = None
    latency_p90_ms: float | None = None
    latency_p95_ms: float | None = None
    latency_p99_ms: float | None = None
    latency_mean_ms: float | None = None
    latency_std_ms: float | None = None
    latency_cv: float | None = None
    throughput_items_s: float | None = None
    launch_overhead_ratio: float | None = None
    gpu_mem_peak_mb: float | None = None
    gpu_mem_delta_mb: float | None = None
    gpu_mem_framework_mb: float | None = None
    gpu_util_mean: float | None = None
    sm_clock_mean_mhz: float | None = None
    temp_max_c: float | None = None
    power_mean_w: float | None = None
    energy_per_item_mj: float | None = None
    fidelity_cosine: float | None = None
    fidelity_max_abs_err: float | None = None
    top1_agreement: float | None = None
    warnings: list[str] = []
    details: dict[str, Any] = {}
    error: str | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None


class RunDetail(RunOut):
    log_tail: str | None = None
    latencies_ms: list[float] = []
    telemetry: dict[str, Any] = {}
    per_repeat: list[dict[str, Any]] = []


class EnvironmentOut(Schema):
    id: str
    fingerprint_hash: str
    gpu_name: str | None = None
    gpu_memory_mb: float | None = None
    compute_capability: str | None = None
    driver_version: str | None = None
    cuda_version: str | None = None
    torch_version: str | None = None
    onnxruntime_version: str | None = None
    tensorrt_version: str | None = None
    os: str | None = None
    is_wsl: bool = False
    created_at: datetime


class ReportOut(Schema):
    job: JobOut
    model: ModelOut
    spec: dict[str, Any]
    runs: list[RunOut]
    skipped: list[dict[str, Any]]
    recommendation: dict[str, Any] | None = None
    environment: EnvironmentOut | None = None


class RecommendRequest(Schema):
    constraints: Constraints = Constraints()
    persist: bool = False


# --------------------------------------------------------------------------- worker
class WorkerRegister(Schema):
    name: str
    device: Literal["cuda", "cpu"] = "cuda"
    environment: dict[str, Any] = {}


class WorkerOut(Schema):
    id: str
    name: str
    device: str
    environment_id: str | None = None


class RunPlan(Schema):
    id: str
    engine: str
    precision: str
    batch_size: int


class ClaimOut(Schema):
    job_id: str
    model: ModelOut
    spec: dict[str, Any]
    runs: list[RunPlan]
    lease_expires_at: datetime


class HeartbeatOut(Schema):
    ok: bool
    cancelled: bool
    lease_expires_at: datetime | None = None


class RunResultIn(Schema):
    status: Literal["succeeded", "failed"]
    metrics: dict[str, Any] | None = None
    error: str | None = None
    log_tail: str | None = None


class JobCompleteIn(Schema):
    status: Literal["succeeded", "failed"] = "succeeded"
    error: str | None = None
