"""Latency statistics.

Why not just the mean: inference latency is a right-skewed distribution. One stalled
iteration (a clock drop, a page fault, another process on the GPU) barely moves the mean
but is exactly what a user with a p99 SLO feels. Serving systems are specified in
percentiles, so that is what Inferno reports.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class LatencyStats:
    count: int
    mean_ms: float
    std_ms: float
    cv: float  # std / mean - the noise indicator; > 0.05 means "do not trust this run"
    min_ms: float
    p50_ms: float
    p90_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float

    def as_dict(self) -> dict[str, float | int]:
        return asdict(self)


def summarize(samples_ms: Sequence[float]) -> LatencyStats:
    if len(samples_ms) == 0:
        raise ValueError("no latency samples")
    a = np.asarray(samples_ms, dtype=np.float64)
    mean = float(a.mean())
    std = float(a.std(ddof=1)) if a.size > 1 else 0.0
    p50, p90, p95, p99 = (float(x) for x in np.percentile(a, [50, 90, 95, 99]))
    return LatencyStats(
        count=int(a.size),
        mean_ms=mean,
        std_ms=std,
        cv=(std / mean) if mean > 0 else 0.0,
        min_ms=float(a.min()),
        p50_ms=p50,
        p90_ms=p90,
        p95_ms=p95,
        p99_ms=p99,
        max_ms=float(a.max()),
    )


def series_summary(values: Sequence[float | None]) -> dict[str, float] | None:
    """Mean/max of a telemetry series, tolerant of unsupported (None) samples."""
    clean = [float(v) for v in values if v is not None]
    if not clean:
        return None
    a = np.asarray(clean, dtype=np.float64)
    return {"mean": float(a.mean()), "max": float(a.max()), "min": float(a.min())}
