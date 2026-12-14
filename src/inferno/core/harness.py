"""The timing protocol. This file is the product.

Three phases, in this order, for a reason:

1. **Warmup** - the first iterations are not the steady state. They pay for CUDA context
   creation, lazy kernel loading, cuDNN's algorithm search, allocator growth and the GPU
   ramping up from idle clocks. Including them inflates the mean and destroys the tail.

2. **Latency phase** - synchronise after *every* iteration and time it individually.
   The synchronise is the whole point: `infer()` only enqueues work, so without it you
   would be timing a Python function call (microseconds) instead of a forward pass.
   This is the "one request at a time" number a latency SLO is written against
   (MLPerf calls it SingleStream).

3. **Throughput phase** - enqueue many iterations back to back and synchronise once at
   the end. Letting the CPU run ahead of the GPU is exactly what a batching server does,
   and it is the only way to see the GPU's real ceiling. Per-iteration syncing would
   report a lower number by leaving the GPU idle between launches (MLPerf calls this
   Offline).

Reporting the ratio between the two exposes launch-bound models: if the throughput phase
is much faster per iteration than the latency phase, the GPU was waiting on the CPU.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field

from inferno.core.config import RunConfig
from inferno.core.stats import LatencyStats, summarize
from inferno.engines.base import InferenceEngine


@dataclass
class Measurements:
    latency: LatencyStats
    latency_samples_ms: list[float]
    per_repeat: list[dict]
    throughput_items_s: float
    throughput_per_iter_ms: float
    throughput_elapsed_s: float
    warmup_iters_done: int
    warmup_ms: float
    # >1 means the GPU was starved between launches in the latency phase - i.e. the model
    # is small enough that kernel launch / synchronisation overhead dominates.
    launch_overhead_ratio: float = field(default=0.0)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["latency"] = self.latency.as_dict()
        return d


def warmup(engine: InferenceEngine, cfg: RunConfig) -> tuple[int, float]:
    t0 = time.perf_counter()
    done = 0
    while done < cfg.warmup_iters or (time.perf_counter() - t0) < cfg.warmup_seconds:
        engine.infer()
        engine.sync()
        done += 1
        if done >= cfg.warmup_iters and cfg.warmup_seconds <= 0:
            break
        if done > 100_000:  # pragma: no cover - runaway guard
            break
    return done, (time.perf_counter() - t0) * 1000


def latency_phase(engine: InferenceEngine, cfg: RunConfig) -> tuple[list[float], list[dict]]:
    all_samples: list[float] = []
    per_repeat: list[dict] = []
    for r in range(cfg.repeats):
        samples: list[float] = []
        for _ in range(cfg.iters):
            t0 = time.perf_counter_ns()
            engine.infer()
            engine.sync()  # <- without this you are timing the launch, not the work
            samples.append((time.perf_counter_ns() - t0) / 1e6)
        all_samples.extend(samples)
        stats = summarize(samples)
        per_repeat.append({"repeat": r, **stats.as_dict()})
        if cfg.cooldown_s and r < cfg.repeats - 1:
            time.sleep(cfg.cooldown_s)
    return all_samples, per_repeat


def throughput_phase(engine: InferenceEngine, cfg: RunConfig) -> tuple[float, float]:
    engine.sync()
    t0 = time.perf_counter()
    for _ in range(cfg.throughput_iters):
        engine.infer()
    engine.sync()  # one sync for the whole burst
    elapsed = time.perf_counter() - t0
    items = cfg.throughput_iters * cfg.batch_size
    return (items / elapsed if elapsed > 0 else 0.0), elapsed


def measure(engine: InferenceEngine, cfg: RunConfig) -> Measurements:
    warm_iters, warm_ms = warmup(engine, cfg)
    samples, per_repeat = latency_phase(engine, cfg)
    items_s, elapsed = throughput_phase(engine, cfg)

    stats = summarize(samples)
    per_iter_ms = (elapsed / cfg.throughput_iters) * 1000 if cfg.throughput_iters else 0.0
    ratio = (stats.p50_ms / per_iter_ms) if per_iter_ms > 0 else 0.0
    return Measurements(
        latency=stats,
        latency_samples_ms=samples,
        per_repeat=per_repeat,
        throughput_items_s=items_s,
        throughput_per_iter_ms=per_iter_ms,
        throughput_elapsed_s=elapsed,
        warmup_iters_done=warm_iters,
        warmup_ms=warm_ms,
        launch_overhead_ratio=ratio,
    )
