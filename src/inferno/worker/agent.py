"""Worker agent: claim a job, run it, post results, repeat.

Runs on the machine with the GPU. It only makes *outbound* HTTPS calls, so it works from
a laptop behind NAT against an API deployed anywhere.

Two details that matter more than they look:

* **Heartbeats run on their own thread.** A single TensorRT build can take longer than the
  lease, and a worker that goes quiet is presumed dead - its job would be handed to
  someone else while it was still working on it.
* **Runs are executed by `run_isolated`,** so a crash inside a run (VRAM exhaustion, a
  driver fault) costs one failed row, not the whole job. The agent stays up to report it.
"""

from __future__ import annotations

import platform
import threading
import time
from pathlib import Path

import httpx

from inferno.core.config import BenchmarkSpec, ModelRef
from inferno.core.matrix import build_run_config
from inferno.core.runner import ensure_reference, run_isolated
from inferno.settings import settings

HEARTBEAT_SECONDS = 30


class WorkerAgent:
    def __init__(
        self,
        api_url: str,
        name: str | None = None,
        poll_seconds: float = 3.0,
        device_override: str | None = None,
        token: str | None = None,
    ):
        self.api = api_url.rstrip("/") + "/api/v1"
        self.name = name or f"{platform.node()}-worker"
        self.poll_seconds = poll_seconds
        self.token = token or settings.worker_token
        self.client = httpx.Client(
            headers={"Authorization": f"Bearer {self.token}"}, timeout=60.0
        )
        self.worker_id: str | None = None
        self.environment: dict = {}
        self.device = device_override or self._detect_device()
        self._cancelled = threading.Event()

    # -- setup -------------------------------------------------------------
    @staticmethod
    def _detect_device() -> str:
        try:
            import torch

            return "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            return "cpu"

    def register(self) -> str:
        from inferno.core.env import collect

        self.environment = collect(settings.gpu_index)
        resp = self.client.post(
            f"{self.api}/worker/register",
            json={"name": self.name, "device": self.device, "environment": self.environment},
        )
        resp.raise_for_status()
        self.worker_id = resp.json()["id"]
        gpu = (self.environment.get("nvml") or {}).get("gpu_name") or self.device
        print(f"[worker] registered as {self.name} ({self.worker_id}) on {gpu}")
        return self.worker_id

    # -- main loop ---------------------------------------------------------
    def run(self, once: bool = False) -> None:
        if self.worker_id is None:
            self.register()
        print(f"[worker] polling {self.api} every {self.poll_seconds:g}s (device={self.device})")
        while True:
            claim = self._claim()
            if claim is None:
                if once:
                    print("[worker] no work; exiting (--once)")
                    return
                time.sleep(self.poll_seconds)
                continue
            try:
                self._process_job(claim)
            except Exception as exc:  # a bug here must not kill the agent
                print(f"[worker] job {claim['job_id']} failed: {type(exc).__name__}: {exc}")
                self._post(
                    f"/worker/jobs/{claim['job_id']}/complete",
                    json={"status": "failed", "error": f"{type(exc).__name__}: {exc}"},
                )
            if once:
                return

    def _claim(self) -> dict | None:
        resp = self.client.post(
            f"{self.api}/worker/claim",
            params={"worker_id": self.worker_id, "device": self.device},
        )
        if resp.status_code == 204:
            return None
        resp.raise_for_status()
        return resp.json()

    def _post(self, path: str, **kwargs) -> httpx.Response | None:
        try:
            resp = self.client.post(f"{self.api}{path}", **kwargs)
            resp.raise_for_status()
            return resp
        except Exception as exc:
            print(f"[worker] POST {path} failed: {exc}")
            return None

    # -- job execution -----------------------------------------------------
    def _heartbeat_loop(self, job_id: str, stop: threading.Event) -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            try:
                resp = self.client.post(
                    f"{self.api}/worker/jobs/{job_id}/heartbeat",
                    params={"worker_id": self.worker_id},
                )
                if resp.status_code == 200 and resp.json().get("cancelled"):
                    print("[worker] job cancelled by the user; stopping after this run")
                    self._cancelled.set()
                    return
            except Exception as exc:
                print(f"[worker] heartbeat failed: {exc}")

    def _localize_model(self, model: dict) -> ModelRef:
        """Make the model available on *this* machine."""
        ref = ModelRef(
            name=model["name"],
            source=model["source"],
            input_name=model["input_name"],
            input_shape=tuple(model["input_shape"]),
            task=model.get("task", "other"),
            pretrained=model.get("pretrained", True),
        )
        if model["source"] == "onnx":
            dest = settings.data_dir / "uploads" / f"{model['id']}.onnx"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                resp = self.client.get(f"{self.api}/models/{model['id']}/file")
                resp.raise_for_status()
                dest.write_bytes(resp.content)
                print(f"[worker] downloaded model to {dest}")
            ref.path = dest
        return ref

    def _process_job(self, claim: dict) -> None:
        job_id = claim["job_id"]
        self._cancelled.clear()
        stop = threading.Event()
        beat = threading.Thread(
            target=self._heartbeat_loop, args=(job_id, stop), daemon=True, name="heartbeat"
        )
        beat.start()

        try:
            spec = BenchmarkSpec.model_validate(claim["spec"])
            spec.model = self._localize_model(claim["model"])
            workdir = settings.data_dir / "jobs" / job_id
            workdir.mkdir(parents=True, exist_ok=True)
            plans = claim["runs"]
            print(f"[worker] job {job_id}: {len(plans)} runs on {spec.model.name}")

            # FP32 references first, so fidelity is measured against a real baseline.
            references: dict[int, Path | None] = {}
            for batch_size in sorted({p["batch_size"] for p in plans}):
                references[batch_size] = ensure_reference(
                    spec.model, batch_size, spec.device, workdir, seed=spec.seed
                )

            for i, plan in enumerate(plans, start=1):
                if self._cancelled.is_set():
                    print("[worker] stopping: job cancelled")
                    return
                cfg = build_run_config(
                    spec,
                    plan["engine"],
                    plan["precision"],
                    plan["batch_size"],
                    workdir=workdir,
                    run_id=plan["id"],
                )
                cfg.reference_path = references.get(cfg.batch_size)
                self._post(f"/worker/runs/{plan['id']}/start")
                print(f"[worker]   ({i}/{len(plans)}) {cfg.label} ...")

                result = run_isolated(cfg, workdir=workdir)
                metrics = result.metrics or {}
                if result.status == "succeeded":
                    metrics["environment"] = self.environment
                    lat = metrics.get("latency", {})
                    print(
                        f"[worker]   ({i}/{len(plans)}) {cfg.label} "
                        f"p50 {lat.get('p50_ms', 0):.2f} ms  "
                        f"{metrics.get('throughput_items_s', 0):,.0f} items/s"
                    )
                else:
                    print(f"[worker]   ({i}/{len(plans)}) {cfg.label} FAILED: {result.error}")

                try:
                    self.client.put(
                        f"{self.api}/worker/runs/{plan['id']}",
                        json={
                            "status": result.status,
                            "metrics": metrics or None,
                            "error": result.error,
                            "log_tail": result.log_tail,
                        },
                    ).raise_for_status()
                except Exception as exc:
                    # Idempotent endpoint: one retry covers a transient blip.
                    print(f"[worker] result upload failed ({exc}); retrying once")
                    time.sleep(2)
                    self.client.put(
                        f"{self.api}/worker/runs/{plan['id']}",
                        json={
                            "status": result.status,
                            "metrics": metrics or None,
                            "error": result.error,
                            "log_tail": result.log_tail,
                        },
                    )

            resp = self._post(f"/worker/jobs/{job_id}/complete", json={"status": "succeeded"})
            if resp is not None:
                rec = (resp.json() or {}).get("recommendation") or {}
                chosen = (rec.get("chosen") or {}).get("label")
                print(f"[worker] job {job_id} done. Recommended: {chosen or 'n/a'}")
        finally:
            stop.set()
