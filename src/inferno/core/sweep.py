"""Run a whole BenchmarkSpec locally, without the API or a database.

This is what `inferno bench` drives, and what the worker reuses per job. Keeping it here
(rather than inside the worker) means the measurement path is identical whether a run was
started from the CLI or from the dashboard - so results from both are comparable.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from inferno.core.config import BenchmarkSpec, RunConfig
from inferno.core.matrix import SkippedConfig, expand
from inferno.core.runner import RunResult, ensure_reference, run_isolated
from inferno.recommend.recommender import Recommendation, candidate_from_metrics, recommend

ProgressFn = Callable[[str, RunConfig, int, int, RunResult | None], None]


@dataclass
class SweepResult:
    spec: BenchmarkSpec
    results: list[RunResult] = field(default_factory=list)
    skipped: list[SkippedConfig] = field(default_factory=list)
    environment: dict = field(default_factory=dict)
    recommendation: Recommendation | None = None
    started_at: float = 0.0
    finished_at: float = 0.0

    @property
    def succeeded(self) -> list[RunResult]:
        return [r for r in self.results if r.status == "succeeded"]

    def as_dict(self) -> dict:
        return {
            "spec": self.spec.model_dump(mode="json"),
            "environment": self.environment,
            "results": [r.as_dict() for r in self.results],
            "skipped": [s.__dict__ for s in self.skipped],
            "recommendation": self.recommendation.as_dict() if self.recommendation else None,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


def run_sweep(
    spec: BenchmarkSpec,
    workdir: Path,
    progress: ProgressFn | None = None,
    collect_env: bool = True,
) -> SweepResult:
    from inferno.core.env import collect

    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    out = SweepResult(spec=spec, started_at=time.time())
    if collect_env:
        out.environment = collect()

    runs, out.skipped = expand(spec, workdir=workdir)

    # One FP32 reference per batch size, produced before anything is compared to it.
    references: dict[int, Path | None] = {}
    for batch_size in sorted({r.batch_size for r in runs}):
        if progress:
            sample = next(r for r in runs if r.batch_size == batch_size)
            progress("reference", sample, 0, len(runs), None)
        references[batch_size] = ensure_reference(
            spec.model, batch_size, spec.device, workdir, seed=spec.seed
        )

    total = len(runs)
    for i, cfg in enumerate(runs, start=1):
        cfg.reference_path = references.get(cfg.batch_size)
        if progress:
            progress("start", cfg, i, total, None)
        result = run_isolated(cfg, workdir=workdir)
        out.results.append(result)
        if progress:
            progress("done", cfg, i, total, result)

    candidates = [
        candidate_from_metrics(r.run_id, r.metrics) for r in out.succeeded if r.metrics
    ]
    if candidates:
        out.recommendation = recommend(candidates, spec.constraints)
    out.finished_at = time.time()
    return out
