"""Writing results in, and reading reports out."""

from __future__ import annotations

from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from inferno.core.config import Constraints, ModelRef
from inferno.db.models import (
    BenchmarkJob,
    Environment,
    Model,
    Recommendation,
    Run,
    RunSeries,
    utcnow,
)
from inferno.recommend.recommender import Candidate, recommend

MAX_SERIES_POINTS = 1000


def model_ref_from_row(row: Model) -> ModelRef:
    return ModelRef(
        name=row.name,
        source=row.source,  # type: ignore[arg-type]
        path=row.file_path,
        input_name=row.input_name,
        input_shape=tuple(row.input_shape),
        task=row.task,  # type: ignore[arg-type]
        pretrained=row.pretrained,
    )


def _downsample(values: list, max_points: int = MAX_SERIES_POINTS) -> list:
    if len(values) <= max_points:
        return values
    step = len(values) / max_points
    return [values[int(i * step)] for i in range(max_points)]


def get_or_create_environment(db: Session, info: dict[str, Any]) -> Environment | None:
    """Fingerprints are deduplicated: one row per (hardware + library stack)."""
    if not info or not info.get("fingerprint_hash"):
        return None
    fp = info["fingerprint_hash"]
    existing = db.execute(
        select(Environment).where(Environment.fingerprint_hash == fp)
    ).scalars().first()
    if existing:
        return existing
    nvml = info.get("nvml") or {}
    env = Environment(
        fingerprint_hash=fp,
        gpu_name=nvml.get("gpu_name") or info.get("gpu_name_torch"),
        gpu_memory_mb=nvml.get("gpu_memory_mb"),
        compute_capability=nvml.get("compute_capability") or info.get("compute_capability_torch"),
        driver_version=nvml.get("driver_version"),
        cuda_version=info.get("torch_cuda"),
        torch_version=info.get("torch"),
        onnxruntime_version=info.get("onnxruntime"),
        tensorrt_version=info.get("tensorrt"),
        os=info.get("os"),
        is_wsl=bool(info.get("is_wsl")),
        raw=info,
    )
    db.add(env)
    db.flush()
    return env


def apply_metrics(db: Session, run: Run, metrics: dict[str, Any]) -> None:
    """Fold one run's metrics blob into typed columns plus its series row."""
    latency = metrics.get("latency") or {}
    fidelity = metrics.get("fidelity") or {}

    run.build_time_ms = metrics.get("build_time_ms")
    run.cache_hit = metrics.get("cache_hit")
    run.latency_p50_ms = latency.get("p50_ms")
    run.latency_p90_ms = latency.get("p90_ms")
    run.latency_p95_ms = latency.get("p95_ms")
    run.latency_p99_ms = latency.get("p99_ms")
    run.latency_mean_ms = latency.get("mean_ms")
    run.latency_std_ms = latency.get("std_ms")
    run.latency_cv = latency.get("cv")
    run.throughput_items_s = metrics.get("throughput_items_s")
    run.launch_overhead_ratio = metrics.get("launch_overhead_ratio")
    run.gpu_mem_peak_mb = metrics.get("gpu_mem_peak_mb")
    run.gpu_mem_delta_mb = metrics.get("gpu_mem_delta_mb")
    run.gpu_mem_framework_mb = metrics.get("gpu_mem_framework_mb")
    run.gpu_util_mean = metrics.get("gpu_util_mean")
    run.sm_clock_mean_mhz = metrics.get("sm_clock_mean_mhz")
    run.temp_max_c = metrics.get("temp_max_c")
    run.power_mean_w = metrics.get("power_mean_w")
    run.energy_per_item_mj = metrics.get("energy_per_item_mj")
    run.fidelity_cosine = fidelity.get("cosine")
    run.fidelity_max_abs_err = fidelity.get("max_abs_err")
    run.top1_agreement = fidelity.get("top1_agreement")
    run.warnings = metrics.get("warnings") or []
    run.details = {
        "prepare": metrics.get("prepare_details") or {},
        "artifact_path": metrics.get("artifact_path"),
        "warmup_iters": metrics.get("warmup_iters"),
        "warmup_ms": metrics.get("warmup_ms"),
        "throughput_per_iter_ms": metrics.get("throughput_per_iter_ms"),
        "telemetry_available": metrics.get("telemetry_available"),
        "duration_s": metrics.get("duration_s"),
    }

    telemetry = metrics.get("telemetry") or {}
    series = db.get(RunSeries, run.id) or RunSeries(run_id=run.id)
    series.latencies_ms = _downsample(metrics.get("latency_samples_ms") or [])
    series.telemetry = {
        k: (_downsample(v) if isinstance(v, list) else v) for k, v in telemetry.items()
    }
    series.per_repeat = metrics.get("per_repeat") or []
    db.add(series)


def run_to_candidate(run: Run) -> Candidate:
    return Candidate(
        id=run.id,
        engine=run.engine,
        precision=run.precision,
        batch_size=run.batch_size,
        latency_p50_ms=run.latency_p50_ms,
        latency_p99_ms=run.latency_p99_ms,
        throughput_items_s=run.throughput_items_s,
        memory_mb=run.gpu_mem_delta_mb or run.gpu_mem_peak_mb or run.gpu_mem_framework_mb,
        cosine=run.fidelity_cosine,
        top1_agreement=run.top1_agreement,
        energy_per_item_mj=run.energy_per_item_mj,
        build_time_ms=run.build_time_ms,
        warnings=list(run.warnings or []),
    )


def build_recommendation(
    db: Session,
    job: BenchmarkJob,
    constraints: Constraints | None = None,
    persist: bool = True,
) -> dict | None:
    runs = [r for r in job.runs if r.status == "succeeded"]
    if not runs:
        return None
    k = constraints or Constraints(**(job.constraints or {}))
    rec = recommend([run_to_candidate(r) for r in runs], k)
    payload = rec.as_dict()
    if persist:
        row = Recommendation(
            job_id=job.id,
            constraints=k.model_dump(mode="json"),
            objective=rec.objective,
            chosen_run_id=(rec.chosen or {}).get("id"),
            pareto_run_ids=[p.get("id") for p in rec.pareto],
            payload=payload,
            created_at=utcnow(),
        )
        db.add(row)
        db.commit()
    return payload


def latest_recommendation(db: Session, job_id: str) -> dict | None:
    row = db.execute(
        select(Recommendation)
        .where(Recommendation.job_id == job_id)
        .order_by(Recommendation.created_at.desc())
        .limit(1)
    ).scalars().first()
    return row.payload if row else None
