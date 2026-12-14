"""Database schema.

Shape of the data: a model has many benchmark jobs, a job has many runs (one per cell of
the matrix), and a run has one bulky series row.

Column choices worth defending in an interview:

* **Typed columns for anything you filter, sort or chart on** (latency, throughput,
  memory); **JSON for things whose shape will keep changing** (the spec, the environment
  fingerprint, prepare details). Putting latency in JSON would make "show me every
  ResNet-50 p99 on this driver" a full scan.
* **`run_series` is a separate table** holding the per-iteration samples and the telemetry
  timeline. One row per run with arrays, not one row per sample - a 24-run sweep would
  otherwise write ~100k sample rows nobody queries individually - and it keeps the `runs`
  table small enough to stay in cache for the list views.
* **String(32) hex ids** instead of a native UUID type, so the identical schema runs on
  SQLite (tests, laptop) and PostgreSQL (deployment).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    """Naive UTC.

    Deliberate: SQLite's DATETIME silently drops tzinfo, so mixing aware and naive values
    blows up on the first `lease_expires_at < now` comparison. Everything in this schema
    is UTC; the API tells clients so by stamping a Z on the way out.
    """
    return datetime.now(UTC).replace(tzinfo=None)


class Base(DeclarativeBase):
    pass


class Model(Base):
    __tablename__ = "models"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(128), index=True)
    source: Mapped[str] = mapped_column(String(16), default="zoo")  # zoo | onnx
    task: Mapped[str] = mapped_column(String(32), default="classification")
    input_name: Mapped[str] = mapped_column(String(64), default="input")
    input_shape: Mapped[list] = mapped_column(JSON)  # without the batch dimension
    dtype: Mapped[str] = mapped_column(String(16), default="float32")
    pretrained: Mapped[bool] = mapped_column(Boolean, default=True)
    file_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    sha256: Mapped[str | None] = mapped_column(String(64), nullable=True)
    size_bytes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)

    jobs: Mapped[list[BenchmarkJob]] = relationship(back_populates="model")


class Environment(Base):
    """Deduplicated hardware + software fingerprint. Results are only comparable within one."""

    __tablename__ = "environments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    fingerprint_hash: Mapped[str] = mapped_column(String(32), unique=True, index=True)
    gpu_name: Mapped[str | None] = mapped_column(String(128), nullable=True)
    gpu_memory_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    compute_capability: Mapped[str | None] = mapped_column(String(8), nullable=True)
    driver_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    cuda_version: Mapped[str | None] = mapped_column(String(16), nullable=True)
    torch_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    onnxruntime_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    tensorrt_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    os: Mapped[str | None] = mapped_column(String(64), nullable=True)
    is_wsl: Mapped[bool] = mapped_column(Boolean, default=False)
    raw: Mapped[dict] = mapped_column(JSON, default=dict)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)


class Worker(Base):
    __tablename__ = "workers"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(128))
    environment_id: Mapped[str | None] = mapped_column(
        ForeignKey("environments.id"), nullable=True
    )
    device: Mapped[str] = mapped_column(String(8), default="cuda")
    status: Mapped[str] = mapped_column(String(16), default="idle")  # idle | busy | gone
    last_heartbeat_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)


class BenchmarkJob(Base):
    """A sweep request. This table is also the queue (see api/services/queue.py)."""

    __tablename__ = "benchmark_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    model_id: Mapped[str] = mapped_column(ForeignKey("models.id"), index=True)
    spec: Mapped[dict] = mapped_column(JSON)
    constraints: Mapped[dict] = mapped_column(JSON, default=dict)
    skipped: Mapped[list] = mapped_column(JSON, default=list)
    # Promoted out of `spec` so the claim query can filter on it: a CPU-only worker must
    # not pick up a CUDA job and fail every run in it.
    device: Mapped[str] = mapped_column(String(8), default="cuda", index=True)
    status: Mapped[str] = mapped_column(String(16), default="queued", index=True)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    worker_id: Mapped[str | None] = mapped_column(ForeignKey("workers.id"), nullable=True)
    # The lease: a claimed job that stops being heartbeated becomes claimable again.
    lease_expires_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=False), nullable=True
    )
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)

    model: Mapped[Model] = relationship(back_populates="jobs")
    runs: Mapped[list[Run]] = relationship(
        back_populates="job", cascade="all, delete-orphan", order_by="Run.position"
    )

    __table_args__ = (Index("ix_jobs_claim", "status", "priority", "created_at"),)


class Run(Base):
    """One cell of the matrix: one engine, one precision, one batch size."""

    __tablename__ = "runs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = mapped_column(ForeignKey("benchmark_jobs.id"), index=True)
    engine: Mapped[str] = mapped_column(String(32), index=True)
    precision: Mapped[str] = mapped_column(String(8), index=True)
    batch_size: Mapped[int] = mapped_column(Integer, index=True)
    # Execution order decided at submit time (the matrix is interleaved on purpose, so
    # thermal drift does not always land on the same engine).
    position: Mapped[int] = mapped_column(Integer, default=0)
    status: Mapped[str] = mapped_column(String(16), default="pending")
    environment_id: Mapped[str | None] = mapped_column(
        ForeignKey("environments.id"), nullable=True
    )

    build_time_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    cache_hit: Mapped[bool | None] = mapped_column(Boolean, nullable=True)

    latency_p50_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_p90_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_p95_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_p99_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_mean_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_std_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    latency_cv: Mapped[float | None] = mapped_column(Float, nullable=True)
    throughput_items_s: Mapped[float | None] = mapped_column(Float, nullable=True)
    launch_overhead_ratio: Mapped[float | None] = mapped_column(Float, nullable=True)

    gpu_mem_peak_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_mem_delta_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_mem_framework_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_util_mean: Mapped[float | None] = mapped_column(Float, nullable=True)
    sm_clock_mean_mhz: Mapped[float | None] = mapped_column(Float, nullable=True)
    temp_max_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    power_mean_w: Mapped[float | None] = mapped_column(Float, nullable=True)
    energy_per_item_mj: Mapped[float | None] = mapped_column(Float, nullable=True)

    fidelity_cosine: Mapped[float | None] = mapped_column(Float, nullable=True)
    fidelity_max_abs_err: Mapped[float | None] = mapped_column(Float, nullable=True)
    top1_agreement: Mapped[float | None] = mapped_column(Float, nullable=True)

    warnings: Mapped[list] = mapped_column(JSON, default=list)
    details: Mapped[dict] = mapped_column(JSON, default=dict)
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    log_tail: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=False), nullable=True)

    job: Mapped[BenchmarkJob] = relationship(back_populates="runs")
    series: Mapped[RunSeries | None] = relationship(
        back_populates="run", cascade="all, delete-orphan", uselist=False
    )

    __table_args__ = (
        UniqueConstraint("job_id", "engine", "precision", "batch_size", name="uq_run_cell"),
    )


class RunSeries(Base):
    """The bulky part of a run, kept out of the table you list and sort."""

    __tablename__ = "run_series"

    run_id: Mapped[str] = mapped_column(ForeignKey("runs.id"), primary_key=True)
    latencies_ms: Mapped[list] = mapped_column(JSON, default=list)
    telemetry: Mapped[dict] = mapped_column(JSON, default=dict)
    per_repeat: Mapped[list] = mapped_column(JSON, default=list)

    run: Mapped[Run] = relationship(back_populates="series")


class Recommendation(Base):
    __tablename__ = "recommendations"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    job_id: Mapped[str] = mapped_column(ForeignKey("benchmark_jobs.id"), index=True)
    constraints: Mapped[dict] = mapped_column(JSON, default=dict)
    objective: Mapped[str] = mapped_column(String(16), default="throughput")
    chosen_run_id: Mapped[str | None] = mapped_column(ForeignKey("runs.id"), nullable=True)
    pareto_run_ids: Mapped[list] = mapped_column(JSON, default=list)
    payload: Mapped[dict] = mapped_column(JSON, default=dict)  # full Recommendation.as_dict()
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=False), default=utcnow)
