"""Turn a BenchmarkSpec into the concrete list of runs to execute.

Two outputs, both useful: the runnable configs, and the *skipped* ones with a reason.
Showing "pytorch/int8 - not supported yet" in the report is better than silently
producing a smaller table than the user asked for.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path

from inferno.core.config import BenchmarkSpec, EngineName, RunConfig, TrtProfileMode
from inferno.engines.capabilities import skip_reason


@dataclass(frozen=True)
class SkippedConfig:
    engine: str
    precision: str
    batch_size: int
    reason: str


def _trt_profile(spec: BenchmarkSpec, batch_size: int) -> tuple[int, int, int] | None:
    if spec.trt_profile_mode is TrtProfileMode.PER_BATCH:
        return (batch_size, batch_size, batch_size)
    lo, hi = min(spec.batch_sizes), max(spec.batch_sizes)
    mid = spec.batch_sizes[len(spec.batch_sizes) // 2]
    return (lo, mid, hi)


def build_run_config(
    spec: BenchmarkSpec,
    engine: str,
    precision: str,
    batch_size: int,
    workdir: Path | None = None,
    run_id: str | None = None,
) -> RunConfig:
    """One cell of the matrix, with the sweep-wide settings applied.

    Shared by `expand()` (CLI path) and the worker (which must reuse the run ids the API
    already created), so both paths measure with identical parameters.
    """
    cfg = RunConfig(
        model=spec.model,
        engine=engine,  # type: ignore[arg-type]
        precision=precision,  # type: ignore[arg-type]
        batch_size=batch_size,
        device=spec.device,
        warmup_iters=spec.warmup_iters,
        warmup_seconds=spec.warmup_seconds,
        iters=spec.iters,
        repeats=spec.repeats,
        throughput_iters=spec.throughput_iters,
        cooldown_s=spec.cooldown_s,
        timeout_s=spec.timeout_s,
        seed=spec.seed,
        trt_profile=_trt_profile(spec, batch_size),
        trt_workspace_mb=spec.trt_workspace_mb,
        workdir=workdir or Path("."),
    )
    if run_id:
        cfg.run_id = run_id
    return cfg


def expand(
    spec: BenchmarkSpec, workdir: Path | None = None
) -> tuple[list[RunConfig], list[SkippedConfig]]:
    runs: list[RunConfig] = []
    skipped: list[SkippedConfig] = []

    for engine in spec.engines:
        # An uploaded ONNX file has no Python module behind it, so eager PyTorch cannot
        # run it. Say so in the report instead of dropping the row.
        source_reason = (
            "model was uploaded as ONNX; there is no PyTorch graph to run"
            if spec.model.source == "onnx" and engine is EngineName.PYTORCH
            else None
        )
        for precision in spec.precisions:
            reason = source_reason or skip_reason(engine, precision, spec.device)
            for batch_size in spec.batch_sizes:
                if reason:
                    skipped.append(SkippedConfig(str(engine), str(precision), batch_size, reason))
                    continue
                runs.append(
                    build_run_config(spec, engine, precision, batch_size, workdir=workdir)
                )

    if spec.shuffle:
        # Deterministic shuffle: reproducible, but no engine is systematically last
        # (and therefore hottest / slowest) across the sweep.
        random.Random(spec.seed).shuffle(runs)
    return runs, skipped
