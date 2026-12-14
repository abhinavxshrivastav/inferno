"""Benchmark jobs: submit, track, report, re-rank.

Submitting returns **202 Accepted**, not a result. A sweep takes minutes (a single
TensorRT build can take one), so the request creates the job plus one `runs` row per cell
of the matrix and hands back an id. The dashboard polls; the worker does the work.

Expanding the matrix at submit time - rather than on the worker - means progress is
`7/24 done` from the first second, skipped combinations are explained up front, and a
worker that dies is replaced without losing the plan.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from sqlalchemy import select

from inferno.api.deps import DbSession
from inferno.api.schemas import (
    BenchmarkCreate,
    EnvironmentOut,
    JobCreated,
    JobOut,
    ModelOut,
    Progress,
    RecommendRequest,
    ReportOut,
    RunOut,
)
from inferno.api.services import queue
from inferno.api.services.results import (
    build_recommendation,
    latest_recommendation,
    model_ref_from_row,
)
from inferno.core.config import BenchmarkSpec
from inferno.core.matrix import expand
from inferno.db.models import BenchmarkJob, Environment, Model, Run, utcnow

router = APIRouter(tags=["benchmarks"])


def _job_out(db, job: BenchmarkJob) -> JobOut:
    counts = queue.progress(db, job.id)
    model = db.get(Model, job.model_id)
    return JobOut(
        id=job.id,
        model_id=job.model_id,
        model_name=model.name if model else None,
        status=job.status,
        priority=job.priority,
        device=(job.spec or {}).get("device"),
        progress=Progress(**counts),
        worker_id=job.worker_id,
        error=job.error,
        created_at=job.created_at,
        started_at=job.started_at,
        finished_at=job.finished_at,
    )


@router.post("/benchmarks", response_model=JobCreated, status_code=202)
def create_benchmark(payload: BenchmarkCreate, db: DbSession) -> JobCreated:
    model = db.get(Model, payload.model_id)
    if model is None:
        raise HTTPException(404, "model not found")

    spec = BenchmarkSpec(
        model=model_ref_from_row(model),
        engines=payload.engines,
        precisions=payload.precisions,
        batch_sizes=payload.batch_sizes,
        device=payload.device,
        warmup_iters=payload.warmup_iters,
        warmup_seconds=payload.warmup_seconds,
        iters=payload.iters,
        repeats=payload.repeats,
        throughput_iters=payload.throughput_iters,
        cooldown_s=payload.cooldown_s,
        timeout_s=payload.timeout_s,
        seed=payload.seed,
        trt_profile_mode=payload.trt_profile_mode,
        trt_workspace_mb=payload.trt_workspace_mb,
        shuffle=payload.shuffle,
        constraints=payload.constraints,
    )
    configs, skipped = expand(spec)
    if not configs:
        raise HTTPException(
            400,
            "nothing to run: every requested combination was skipped. "
            + "; ".join(sorted({s.reason for s in skipped})),
        )

    job = BenchmarkJob(
        model_id=model.id,
        spec=spec.model_dump(mode="json"),
        constraints=payload.constraints.model_dump(mode="json"),
        skipped=[s.__dict__ for s in skipped],
        device=payload.device,
        priority=payload.priority,
        status="queued",
    )
    db.add(job)
    db.flush()
    for i, cfg in enumerate(configs):
        db.add(
            Run(
                job_id=job.id,
                engine=str(cfg.engine),
                precision=str(cfg.precision),
                batch_size=cfg.batch_size,
                position=i,
                status="pending",
            )
        )
    db.commit()
    return JobCreated(
        job_id=job.id,
        status=job.status,
        run_count=len(configs),
        skipped=[s.__dict__ for s in skipped],
    )


@router.get("/benchmarks", response_model=list[JobOut])
def list_benchmarks(
    db: DbSession,
    status: str | None = None,
    model_id: str | None = None,
    limit: int = Query(25, le=200),
    offset: int = 0,
) -> list[JobOut]:
    stmt = select(BenchmarkJob).order_by(BenchmarkJob.created_at.desc())
    if status:
        stmt = stmt.where(BenchmarkJob.status == status)
    if model_id:
        stmt = stmt.where(BenchmarkJob.model_id == model_id)
    jobs = db.execute(stmt.offset(offset).limit(limit)).scalars().all()
    return [_job_out(db, j) for j in jobs]


@router.get("/benchmarks/{job_id}", response_model=JobOut)
def get_benchmark(job_id: str, db: DbSession) -> JobOut:
    job = db.get(BenchmarkJob, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    return _job_out(db, job)


@router.post("/benchmarks/{job_id}/cancel", response_model=JobOut)
def cancel_benchmark(job_id: str, db: DbSession) -> JobOut:
    job = db.get(BenchmarkJob, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    if job.status in {"succeeded", "failed", "cancelled"}:
        raise HTTPException(409, f"job is already {job.status}")
    job.status = "cancelled"
    job.finished_at = utcnow()
    # The worker notices on its next heartbeat and stops after the current run.
    for run in job.runs:
        if run.status == "pending":
            run.status = "skipped"
    db.commit()
    return _job_out(db, job)


@router.get("/benchmarks/{job_id}/report", response_model=ReportOut)
def get_report(job_id: str, db: DbSession) -> ReportOut:
    job = db.get(BenchmarkJob, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    model = db.get(Model, job.model_id)

    env = None
    env_ids = [r.environment_id for r in job.runs if r.environment_id]
    if env_ids:
        env = db.get(Environment, env_ids[0])

    return ReportOut(
        job=_job_out(db, job),
        model=ModelOut.model_validate(model),
        spec=job.spec,
        runs=[RunOut.model_validate(r) for r in job.runs],
        skipped=job.skipped or [],
        recommendation=latest_recommendation(db, job.id),
        environment=EnvironmentOut.model_validate(env) if env else None,
    )


@router.post("/benchmarks/{job_id}/recommend")
def recommend_for_job(job_id: str, payload: RecommendRequest, db: DbSession) -> dict:
    """Re-rank measured runs under different constraints. No GPU work, instant answer.

    This is the "what if my SLO were 10 ms instead of 20?" button: the measurements are
    already on disk, only the decision changes.
    """
    job = db.get(BenchmarkJob, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    rec = build_recommendation(db, job, constraints=payload.constraints, persist=payload.persist)
    if rec is None:
        raise HTTPException(409, "this job has no successful runs yet")
    return rec
