"""Worker endpoints - the data plane's only door into the control plane.

Everything here is outbound-initiated by the worker: register, claim, heartbeat, post
results. That is what lets a GPU sitting behind a home router serve a dashboard hosted in
the cloud without any inbound connectivity, port forwarding or VPN (the same trick
GitHub's self-hosted runners use).

`PUT /worker/runs/{id}` is idempotent on purpose: a worker that posts a result and then
loses the connection retries the same call, and the second attempt overwrites rather than
duplicating.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Response

from inferno.api.deps import DbSession, WorkerAuth
from inferno.api.schemas import (
    ClaimOut,
    HeartbeatOut,
    JobCompleteIn,
    ModelOut,
    RunPlan,
    RunResultIn,
    WorkerOut,
    WorkerRegister,
)
from inferno.api.services import queue
from inferno.api.services.results import (
    apply_metrics,
    build_recommendation,
    get_or_create_environment,
)
from inferno.db.models import BenchmarkJob, Model, Run, Worker, utcnow

router = APIRouter(prefix="/worker", tags=["worker"])


@router.post("/register", response_model=WorkerOut)
def register(payload: WorkerRegister, db: DbSession, _: WorkerAuth = None) -> Worker:
    env = get_or_create_environment(db, payload.environment)
    worker = Worker(
        name=payload.name,
        device=payload.device,
        environment_id=env.id if env else None,
        status="idle",
    )
    db.add(worker)
    db.commit()
    db.refresh(worker)
    return worker


@router.post("/claim", response_model=ClaimOut, responses={204: {"description": "no work"}})
def claim(worker_id: str, db: DbSession, device: str | None = None, _: WorkerAuth = None):
    worker = db.get(Worker, worker_id)
    if worker is None:
        raise HTTPException(404, "unknown worker; register first")
    job = queue.claim_job(db, worker_id, device=device or worker.device)
    if job is None:
        return Response(status_code=204)

    model = db.get(Model, job.model_id)
    pending = [r for r in job.runs if r.status in {"pending", "running"}]
    return ClaimOut(
        job_id=job.id,
        model=ModelOut.model_validate(model),
        spec=job.spec,
        runs=[
            RunPlan(id=r.id, engine=r.engine, precision=r.precision, batch_size=r.batch_size)
            for r in pending
        ],
        lease_expires_at=job.lease_expires_at,
    )


@router.post("/jobs/{job_id}/heartbeat", response_model=HeartbeatOut)
def heartbeat(job_id: str, worker_id: str, db: DbSession, _: WorkerAuth = None) -> HeartbeatOut:
    job = db.get(BenchmarkJob, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    ok, cancelled = queue.heartbeat(db, job, worker_id)
    if not ok:
        raise HTTPException(409, "this job belongs to another worker (your lease expired)")
    return HeartbeatOut(ok=True, cancelled=cancelled, lease_expires_at=job.lease_expires_at)


@router.post("/runs/{run_id}/start")
def start_run(run_id: str, db: DbSession, _: WorkerAuth = None) -> dict:
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    run.status = "running"
    run.started_at = utcnow()
    db.commit()
    return {"ok": True}


@router.put("/runs/{run_id}")
def submit_run_result(
    run_id: str, payload: RunResultIn, db: DbSession, _: WorkerAuth = None
) -> dict:
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "run not found")

    run.status = payload.status
    run.finished_at = utcnow()
    run.error = payload.error
    run.log_tail = payload.log_tail
    if payload.status == "succeeded" and payload.metrics:
        apply_metrics(db, run, payload.metrics)
        env_info = payload.metrics.get("environment")
        if env_info:
            env = get_or_create_environment(db, env_info)
            run.environment_id = env.id if env else None
    db.commit()
    return {"ok": True, "run_id": run.id, "status": run.status}


@router.post("/jobs/{job_id}/complete")
def complete_job(
    job_id: str, payload: JobCompleteIn, db: DbSession, _: WorkerAuth = None
) -> dict:
    job = db.get(BenchmarkJob, job_id)
    if job is None:
        raise HTTPException(404, "job not found")
    queue.finalize(db, job, status=payload.status, error=payload.error)
    rec = build_recommendation(db, job, persist=True)
    return {"ok": True, "status": job.status, "recommendation": rec}
