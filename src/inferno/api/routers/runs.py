"""Single-run detail, including the series a chart needs."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from sqlalchemy import select

from inferno.api.deps import DbSession
from inferno.api.schemas import EnvironmentOut, RunDetail
from inferno.db.models import Environment, Run, RunSeries

router = APIRouter(tags=["runs"])


@router.get("/runs/{run_id}", response_model=RunDetail)
def get_run(run_id: str, db: DbSession) -> RunDetail:
    run = db.get(Run, run_id)
    if run is None:
        raise HTTPException(404, "run not found")
    series = db.get(RunSeries, run_id)
    detail = RunDetail.model_validate(run)
    if series:
        detail.latencies_ms = series.latencies_ms or []
        detail.telemetry = series.telemetry or {}
        detail.per_repeat = series.per_repeat or []
    return detail


@router.get("/environments", response_model=list[EnvironmentOut])
def list_environments(db: DbSession) -> list[Environment]:
    stmt = select(Environment).order_by(Environment.created_at.desc()).limit(50)
    return list(db.execute(stmt).scalars())
