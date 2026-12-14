"""One run = one freshly spawned process.

Why not just call the engines in a loop? Because every runtime keeps memory after you
are done with it:

  * PyTorch's caching allocator holds freed blocks so the next allocation is fast;
  * ONNX Runtime keeps an arena per session;
  * TensorRT holds the engine, the context and its scratch space.

Measured in one process, the second engine's "peak device memory" would include whatever
the first one refused to give back, and the third would look worst of all - purely
because of the order you ran them in. A fresh process gets a fresh CUDA context and a
clean device memory baseline, so the number means something.

It also buys crash isolation, which matters more than it sounds: a TensorRT build that
runs out of VRAM can take the whole process down, and an 8 GB laptop GPU will do that to
you regularly. Here it costs one failed row in the table instead of the whole sweep.
"""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import sys
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from inferno.core.config import Device, ModelRef, Precision, RunConfig
from inferno.core.fidelity import compare
from inferno.core.harness import measure
from inferno.core.stats import series_summary
from inferno.core.telemetry import NvmlSampler
from inferno.settings import settings

# A device that is not idle before we start (another process, a desktop compositor)
# makes the memory delta meaningless.
BUSY_DEVICE_MB = 512.0
NOISY_CV = 0.05
CLOCK_DROP_FRACTION = 0.15


@dataclass
class RunResult:
    run_id: str
    engine: str
    precision: str
    batch_size: int
    status: str  # succeeded | failed
    metrics: dict | None = None
    error: str | None = None
    log_tail: str | None = None
    warnings: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return asdict(self)


def make_input(cfg: RunConfig) -> np.ndarray:
    """The same bytes for every engine at a given (seed, batch size).

    Random normal data stands in for normalised images. Timing does not depend on the
    values for these models - but note that data-dependent operators (NMS in a detector,
    for example) do, which is why detectors should be benchmarked with real frames.
    """
    rng = np.random.default_rng(cfg.seed * 1000 + cfg.batch_size)
    return rng.standard_normal(cfg.model.batched_shape(cfg.batch_size), dtype=np.float32)


def _collect_warnings(cfg: RunConfig, m, telemetry, baseline_mb: float | None) -> list[str]:
    warns: list[str] = []
    if m.latency.cv > NOISY_CV:
        warns.append(
            f"noisy: latency CV {m.latency.cv:.1%} > {NOISY_CV:.0%} "
            "(thermal drift, background load, or too few iterations)"
        )
    if telemetry.throttle_reasons:
        warns.append("throttling: " + ", ".join(sorted(telemetry.throttle_reasons)))
    clocks = [c for c in telemetry.sm_clock_mhz if c]
    if clocks and max(clocks) > 0:
        drop = 1 - (min(clocks) / max(clocks))
        if drop > CLOCK_DROP_FRACTION:
            warns.append(
                f"SM clock fell {drop:.0%} during the run "
                f"({max(clocks):.0f} -> {min(clocks):.0f} MHz): the GPU was throttling"
            )
    if baseline_mb is not None and baseline_mb > BUSY_DEVICE_MB:
        warns.append(
            f"GPU was not idle before the run ({baseline_mb:.0f} MB already in use); "
            "memory numbers include another process"
        )
    if m.launch_overhead_ratio > 1.5:
        warns.append(
            f"launch-bound: single-request latency is {m.launch_overhead_ratio:.1f}x the "
            "per-iteration time when requests are pipelined (the GPU is waiting on the CPU)"
        )
    return warns


def execute_run(cfg: RunConfig) -> dict:
    """Run one config in *this* process. Raises on failure; the caller isolates it."""
    from inferno.engines.registry import get_engine_class

    sampler = NvmlSampler(gpu_index=settings.gpu_index, enabled=cfg.device == "cuda")
    baseline_mb = sampler.device_memory_used_mb()  # before any CUDA context exists

    engine = get_engine_class(cfg.engine)(cfg)
    started = time.time()
    try:
        prep = engine.prepare()
        batch = make_input(cfg)
        engine.set_input(batch)

        sampler.start()
        m = measure(engine, cfg)
        telemetry = sampler.stop()

        outputs = engine.fetch_outputs()
        framework_mb = engine.framework_memory_mb()
    finally:
        engine.close()

    # --- fidelity -----------------------------------------------------
    fidelity = None
    if cfg.reference_path and Path(cfg.reference_path).exists():
        ref = np.load(cfg.reference_path)["output"]
        fidelity = compare(ref, outputs).as_dict()
    if getattr(cfg, "save_reference", False) and cfg.reference_path:
        Path(cfg.reference_path).parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cfg.reference_path, output=outputs)

    # --- memory -------------------------------------------------------
    mem = series_summary(telemetry.mem_mb)
    peak_mb = mem["max"] if mem else None
    have_mem = peak_mb is not None and baseline_mb is not None
    delta_mb = (peak_mb - baseline_mb) if have_mem else None

    util = series_summary(telemetry.util_pct)
    clock = series_summary(telemetry.sm_clock_mhz)
    temp = series_summary(telemetry.temp_c)
    power = series_summary(telemetry.power_w)

    energy_per_item_mj = None
    if power and m.throughput_elapsed_s > 0:
        items = cfg.throughput_iters * cfg.batch_size
        energy_per_item_mj = (power["mean"] * m.throughput_elapsed_s / items) * 1000

    metrics = {
        "engine": str(cfg.engine),
        "precision": str(cfg.precision),
        "batch_size": cfg.batch_size,
        "device": cfg.device,
        "build_time_ms": prep.build_time_ms,
        "artifact_path": prep.artifact_path,
        "cache_hit": prep.cache_hit,
        "prepare_details": prep.details,
        "latency": m.latency.as_dict(),
        "per_repeat": m.per_repeat,
        "throughput_items_s": m.throughput_items_s,
        "throughput_per_iter_ms": m.throughput_per_iter_ms,
        "launch_overhead_ratio": m.launch_overhead_ratio,
        "warmup_iters": m.warmup_iters_done,
        "warmup_ms": m.warmup_ms,
        "gpu_mem_baseline_mb": baseline_mb,
        "gpu_mem_peak_mb": peak_mb,
        "gpu_mem_delta_mb": delta_mb,
        "gpu_mem_framework_mb": framework_mb,
        "gpu_util_mean": util["mean"] if util else None,
        "gpu_util_max": util["max"] if util else None,
        "sm_clock_mean_mhz": clock["mean"] if clock else None,
        "sm_clock_min_mhz": clock["min"] if clock else None,
        "temp_max_c": temp["max"] if temp else None,
        "power_mean_w": power["mean"] if power else None,
        "energy_per_item_mj": energy_per_item_mj,
        "fidelity": fidelity,
        "telemetry_available": sampler.available,
        "telemetry": telemetry.as_dict(),
        "latency_samples_ms": m.latency_samples_ms,
        "started_at": started,
        "duration_s": time.time() - started,
        "warnings": _collect_warnings(cfg, m, telemetry, baseline_mb),
    }
    return metrics


# ---------------------------------------------------------------------------
# subprocess plumbing
# ---------------------------------------------------------------------------
def _child_main(cfg_json: str, result_path: str, log_path: str) -> None:
    """Entry point of the spawned process. Never raises: it writes its outcome instead."""
    # Redirect at the file-descriptor level so native library output (TensorRT's builder,
    # ONNX Runtime's warnings, CUDA errors) is captured too, not just Python's stdout.
    try:
        fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        os.dup2(fd, 1)
        os.dup2(fd, 2)
        sys.stdout = os.fdopen(1, "w", buffering=1)
        sys.stderr = os.fdopen(2, "w", buffering=1)
    except Exception:
        pass

    cfg = RunConfig.model_validate_json(cfg_json)
    payload: dict
    try:
        payload = {"status": "succeeded", "metrics": execute_run(cfg)}
    except Exception as exc:
        payload = {
            "status": "failed",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }
    try:
        Path(result_path).write_text(json.dumps(payload, default=str))
    except Exception:
        traceback.print_exc()


def _tail(path: Path, limit: int = 4000) -> str | None:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return None
    return text[-limit:] if text else None


def run_isolated(cfg: RunConfig, workdir: Path | None = None) -> RunResult:
    workdir = Path(workdir or cfg.workdir) / cfg.run_id
    workdir.mkdir(parents=True, exist_ok=True)
    result_path = workdir / "result.json"
    log_path = workdir / "run.log"

    ctx = mp.get_context("spawn")  # fork + CUDA is undefined behaviour
    proc = ctx.Process(
        target=_child_main,
        args=(cfg.model_dump_json(), str(result_path), str(log_path)),
        name=f"inferno-{cfg.label}",
    )
    proc.start()
    proc.join(timeout=cfg.timeout_s)

    base = dict(
        run_id=cfg.run_id,
        engine=str(cfg.engine),
        precision=str(cfg.precision),
        batch_size=cfg.batch_size,
    )

    if proc.is_alive():
        proc.terminate()
        proc.join(timeout=10)
        return RunResult(
            **base,
            status="failed",
            error=f"timed out after {cfg.timeout_s:.0f}s",
            log_tail=_tail(log_path),
        )

    if result_path.exists():
        payload = json.loads(result_path.read_text())
        if payload.get("status") == "succeeded":
            metrics = payload["metrics"]
            return RunResult(
                **base, status="succeeded", metrics=metrics, warnings=metrics.get("warnings", [])
            )
        return RunResult(
            **base,
            status="failed",
            error=payload.get("error"),
            log_tail=payload.get("traceback") or _tail(log_path),
        )

    # No result file: the process died hard (segfault, OOM killer, CUDA abort).
    code = proc.exitcode
    hint = ""
    if code is not None and code < 0:
        hint = f" (killed by signal {-code}"
        hint += "; out of host memory?)" if code == -9 else ")"
    return RunResult(
        **base,
        status="failed",
        error=f"process exited with code {code}{hint} without writing a result",
        log_tail=_tail(log_path),
    )


def ensure_reference(
    model: ModelRef,
    batch_size: int,
    device: Device,
    workdir: Path,
    seed: int = 0,
    engine: str | None = None,
) -> Path | None:
    """Produce the FP32 outputs every other run is compared against.

    Done in its own subprocess with the same seeded input, so FP16/INT8 fidelity is
    measured against a real baseline rather than against "whatever ran first".
    """
    from inferno.core.config import EngineName

    reference_path = Path(workdir) / f"reference-bs{batch_size}.npz"
    if reference_path.exists():
        return reference_path

    name = engine or (EngineName.PYTORCH if model.source == "zoo" else EngineName.ONNXRUNTIME)
    cfg = RunConfig(
        model=model,
        engine=EngineName(name),
        precision=Precision.FP32,
        batch_size=batch_size,
        device=device,
        warmup_iters=1,
        warmup_seconds=0,
        iters=1,
        repeats=1,
        throughput_iters=1,
        seed=seed,
        workdir=workdir,
        reference_path=reference_path,
        save_reference=True,
        trt_profile=(batch_size, batch_size, batch_size),
    )
    result = run_isolated(cfg, workdir=workdir)
    return reference_path if result.status == "succeeded" and reference_path.exists() else None
