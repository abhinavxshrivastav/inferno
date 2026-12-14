"""The vocabulary of a benchmark: what to run, how many times, and at what precision.

These models are the contract between the CLI, the API, the worker and the run
subprocess. A RunConfig is serialised to JSON and handed to a freshly spawned process,
so everything in here must be JSON-round-trippable.
"""

from __future__ import annotations

import uuid
from enum import StrEnum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field, field_validator

Device = Literal["cuda", "cpu"]


class Precision(StrEnum):
    """Numeric precision of the *compute*, not necessarily of the weights on disk.

    FP32 means *strict* FP32: TF32 is explicitly disabled in PyTorch, ONNX Runtime and
    TensorRT, all three of which enable it by default on Ampere and newer. Without that,
    your "FP32 baseline" is really TF32 and every speedup you report is understated.
    """

    FP32 = "fp32"
    TF32 = "tf32"
    FP16 = "fp16"
    INT8 = "int8"  # week 5 - needs calibration data


class EngineName(StrEnum):
    PYTORCH = "pytorch"
    ONNXRUNTIME = "onnxruntime"
    TENSORRT = "tensorrt"


class TrtProfileMode(StrEnum):
    """How TensorRT optimization profiles are built for a batch-size sweep.

    PER_BATCH builds one engine per batch size (min=opt=max=B): fastest at every point,
    but N builds. SHARED builds a single engine spanning the whole sweep
    (min=smallest, opt=median, max=largest): one build, but kernels are tuned for `opt`
    so the extremes can be slower. Measuring that gap is a week-3 exercise.
    """

    PER_BATCH = "per_batch"
    SHARED = "shared"


class ModelRef(BaseModel):
    """Everything a run subprocess needs to materialise the model on its own."""

    name: str
    source: Literal["zoo", "onnx"] = "zoo"
    # Set for source="onnx" (an uploaded file) - and also filled in by the exporter.
    path: Path | None = None
    input_name: str = "input"
    # Shape WITHOUT the batch dimension, e.g. (3, 224, 224).
    input_shape: tuple[int, ...] = (3, 224, 224)
    dtype: Literal["float32"] = "float32"
    task: Literal["classification", "detection", "other"] = "classification"
    # Random weights are fine for timing but meaningless for accuracy work.
    pretrained: bool = True

    @field_validator("input_shape")
    @classmethod
    def _no_batch_dim(cls, v: tuple[int, ...]) -> tuple[int, ...]:
        if not v or any(d <= 0 for d in v):
            raise ValueError("input_shape must be positive and exclude the batch dimension")
        return v

    def batched_shape(self, batch_size: int) -> tuple[int, ...]:
        return (batch_size, *self.input_shape)


class RunConfig(BaseModel):
    """One cell of the benchmark matrix = one isolated subprocess."""

    run_id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    model: ModelRef
    engine: EngineName
    precision: Precision
    batch_size: int = Field(ge=1)
    device: Device = "cuda"

    # --- measurement protocol (see docs/METHODOLOGY.md) ---
    warmup_iters: int = Field(default=50, ge=0)
    warmup_seconds: float = Field(default=2.0, ge=0)
    iters: int = Field(default=300, ge=1)
    repeats: int = Field(default=3, ge=1)
    throughput_iters: int = Field(default=100, ge=1)
    cooldown_s: float = Field(default=0.0, ge=0)
    timeout_s: float = Field(default=1800.0, gt=0)
    seed: int = 0

    # --- engine specific ---
    trt_profile: tuple[int, int, int] | None = None  # (min, opt, max) batch
    trt_workspace_mb: int = 2048

    # --- plumbing ---
    workdir: Path = Path(".")
    # npz written by the FP32 reference pass; enables fidelity scoring.
    reference_path: Path | None = None
    # Set only for the reference pass itself: store this run's outputs as the baseline.
    save_reference: bool = False

    @property
    def label(self) -> str:
        return f"{self.engine}/{self.precision}/bs{self.batch_size}"


class Constraints(BaseModel):
    """What "best" means for this user. Drives the recommender, never the measurement."""

    max_p99_ms: float | None = None
    max_memory_mb: float | None = None
    min_cosine: float | None = 0.99
    min_top1_agreement: float | None = None
    objective: Literal["throughput", "latency", "memory", "cost"] = "throughput"
    gpu_hourly_usd: float | None = None


class BenchmarkSpec(BaseModel):
    """A sweep request. `matrix.expand()` turns this into RunConfigs."""

    model: ModelRef
    engines: list[EngineName] = [EngineName.PYTORCH, EngineName.ONNXRUNTIME, EngineName.TENSORRT]
    precisions: list[Precision] = [Precision.FP32, Precision.FP16]
    batch_sizes: list[int] = [1, 8, 16, 32]
    device: Device = "cuda"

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
    # Interleave engines instead of grouping them, so thermal drift does not
    # systematically penalise whichever engine happens to run last.
    shuffle: bool = True

    constraints: Constraints = Constraints()

    @field_validator("batch_sizes")
    @classmethod
    def _positive_batches(cls, v: list[int]) -> list[int]:
        if not v or any(b < 1 for b in v):
            raise ValueError("batch_sizes must all be >= 1")
        return sorted(set(v))
