"""Load a sweep JSON produced by `inferno bench` into the database.

The CLI and the worker measure identically, but only the worker's results reach the
dashboard - and the GPU that produces the interesting numbers is often a borrowed one
(Kaggle, Colab, a rented instance) that cannot reach your API. This closes that gap: run
the sweep wherever the GPU is, bring the JSON home, and the dashboard treats it like any
other job.

Nothing is recomputed here. The measurements, the warnings and the environment
fingerprint are carried across exactly as the GPU recorded them.
"""

from __future__ import annotations

import json
from pathlib import Path

from inferno.api.services.results import (
    apply_metrics,
    build_recommendation,
    get_or_create_environment,
)
from inferno.core.config import BenchmarkSpec
from inferno.db.models import BenchmarkJob, Model, Run, utcnow
from inferno.db.session import init_db, session_scope


def import_sweep(path: Path) -> dict:
    """Insert one sweep file as a completed job. Returns a short summary."""
    data = json.loads(Path(path).read_text())
    spec = BenchmarkSpec.model_validate(data["spec"])
    results = data.get("results", [])

    init_db()
    with session_scope() as db:
        environment = get_or_create_environment(db, data.get("environment") or {})

        model = Model(
            name=spec.model.name,
            source=spec.model.source,
            task=spec.model.task,
            input_name=spec.model.input_name,
            input_shape=list(spec.model.input_shape),
            dtype=spec.model.dtype,
            pretrained=spec.model.pretrained,
        )
        db.add(model)
        db.flush()

        succeeded = sum(1 for r in results if r["status"] == "succeeded")
        job = BenchmarkJob(
            model_id=model.id,
            spec=data["spec"],
            constraints=data["spec"].get("constraints") or {},
            skipped=data.get("skipped") or [],
            device=spec.device,
            status="succeeded" if succeeded else "failed",
            started_at=utcnow(),
            finished_at=utcnow(),
        )
        db.add(job)
        db.flush()

        for position, result in enumerate(results):
            run = Run(
                job_id=job.id,
                engine=result["engine"],
                precision=result["precision"],
                batch_size=result["batch_size"],
                position=position,
                status=result["status"],
                environment_id=environment.id if environment else None,
                error=result.get("error"),
                log_tail=result.get("log_tail"),
                started_at=utcnow(),
                finished_at=utcnow(),
            )
            db.add(run)
            db.flush()
            if result["status"] == "succeeded" and result.get("metrics"):
                apply_metrics(db, run, result["metrics"])

        db.flush()
        db.refresh(job)
        recommendation = build_recommendation(db, job, persist=True)

        nvml = (data.get("environment") or {}).get("nvml") or {}
        return {
            "job_id": job.id,
            "model": model.name,
            "runs": len(results),
            "succeeded": succeeded,
            "gpu": nvml.get("gpu_name"),
            "fingerprint": (data.get("environment") or {}).get("fingerprint_hash"),
            "recommended": ((recommendation or {}).get("chosen") or {}).get("label"),
        }
