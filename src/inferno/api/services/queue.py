"""The job queue - a table, not a broker.

`SELECT ... FOR UPDATE SKIP LOCKED` is PostgreSQL's built-in work queue primitive: the row
a worker claims is locked for the duration of the transaction, and other workers *skip*
it instead of blocking. Combined with a lease it gives exactly-once-ish delivery with
automatic recovery, in one table, with no Redis, no broker and no second source of truth
for job state.

Why not Celery/Redis/Kafka? Because the honest answer to "how many jobs per second does
this need?" is "fewer than one". A GPU can run one benchmark at a time; the queue's job is
correctness under crashes, not throughput. Postgres already gives us transactions with the
results, so a worker cannot post a result for a job it no longer owns. When there are many
workers of different kinds, or fan-out to other consumers, that calculus changes.

The lease is the interesting half: a worker that dies mid-job (VRAM OOM, a driver hang,
the laptop lid closing) stops heartbeating, its lease expires, and the next `claim` picks
the job up and resets whatever runs were in flight.
"""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from inferno.db.models import BenchmarkJob, Run, Worker, utcnow

LEASE_SECONDS = 120


def claim_job(db: Session, worker_id: str, device: str | None = None) -> BenchmarkJob | None:
    """Atomically take ownership of one job, including abandoned ones."""
    now = utcnow()
    claimable = or_(
        BenchmarkJob.status == "queued",
        and_(
            BenchmarkJob.status == "running",
            BenchmarkJob.lease_expires_at.is_not(None),
            BenchmarkJob.lease_expires_at < now,
        ),
    )
    stmt = select(BenchmarkJob).where(claimable)
    if device:
        stmt = stmt.where(BenchmarkJob.device == device)
    stmt = (
        stmt.order_by(BenchmarkJob.priority.desc(), BenchmarkJob.created_at)
        .limit(1)
        # No-op on SQLite (single writer), the whole mechanism on PostgreSQL.
        .with_for_update(skip_locked=True)
    )
    job = db.execute(stmt).scalars().first()
    if job is None:
        return None

    if job.status == "running":
        # Reclaiming an abandoned job: anything left mid-flight goes back in the pool.
        for run in job.runs:
            if run.status == "running":
                run.status = "pending"
                run.started_at = None

    job.status = "running"
    job.worker_id = worker_id
    job.started_at = job.started_at or now
    job.lease_expires_at = now + timedelta(seconds=LEASE_SECONDS)

    worker = db.get(Worker, worker_id)
    if worker:
        worker.status = "busy"
        worker.last_heartbeat_at = now
    db.commit()
    return job


def heartbeat(db: Session, job: BenchmarkJob, worker_id: str) -> tuple[bool, bool]:
    """Extend the lease. Returns (ok, cancelled)."""
    if job.worker_id != worker_id:
        return False, False
    now = utcnow()
    cancelled = job.status == "cancelled"
    if not cancelled:
        job.lease_expires_at = now + timedelta(seconds=LEASE_SECONDS)
    worker = db.get(Worker, worker_id)
    if worker:
        worker.last_heartbeat_at = now
    db.commit()
    return True, cancelled


def progress(db: Session, job_id: str) -> dict[str, int]:
    counts = {"total": 0, "pending": 0, "running": 0, "succeeded": 0, "failed": 0}
    for run in db.execute(select(Run).where(Run.job_id == job_id)).scalars():
        counts["total"] += 1
        if run.status in counts:
            counts[run.status] += 1
    return counts


def finalize(db: Session, job: BenchmarkJob, status: str = "succeeded", error: str | None = None):
    counts = progress(db, job.id)
    if status == "succeeded" and counts["succeeded"] == 0 and counts["total"] > 0:
        status, error = "failed", error or "every run failed"
    job.status = status
    job.error = error
    job.finished_at = utcnow()
    job.lease_expires_at = None
    worker = db.get(Worker, job.worker_id) if job.worker_id else None
    if worker:
        worker.status = "idle"
    db.commit()
    return job
