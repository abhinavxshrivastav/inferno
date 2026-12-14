"""Results measured on a machine the API cannot reach still have to reach the dashboard."""

from __future__ import annotations

import json

from inferno.ingest import import_sweep


def sweep_file(tmp_path, *, gpu: str = "Tesla T4"):
    """A minimal sweep JSON. The metrics are synthetic fixtures, not measurements."""

    def metrics(engine, p99, throughput):
        return {
            "engine": engine,
            "precision": "fp32",
            "batch_size": 1,
            "latency": {
                "count": 10,
                "mean_ms": p99,
                "std_ms": 0.1,
                "cv": 0.01,
                "min_ms": p99,
                "p50_ms": p99,
                "p90_ms": p99,
                "p95_ms": p99,
                "p99_ms": p99,
                "max_ms": p99,
            },
            "throughput_items_s": throughput,
            "gpu_mem_delta_mb": 500.0,
            "fidelity": {"cosine": 1.0, "max_abs_err": 0.0, "mean_abs_err": 0.0,
                         "top1_agreement": 1.0},
            "warnings": ["throttling: power cap"],
            "latency_samples_ms": [p99] * 10,
            "telemetry": {"t_ms": [0, 10], "util_pct": [90, 95]},
            "per_repeat": [],
        }

    payload = {
        "spec": {
            "model": {"name": "resnet18", "input_shape": [3, 224, 224]},
            "engines": ["pytorch", "tensorrt"],
            "precisions": ["fp32"],
            "batch_sizes": [1],
            "device": "cuda",
        },
        "environment": {
            "fingerprint_hash": "t4fingerprint",
            "os": "Linux",
            "torch": "2.11.0+cu130",
            "tensorrt": "11.5.0.63",
            "nvml": {"gpu_name": gpu, "driver_version": "580.178.04"},
        },
        "results": [
            {"run_id": "a", "engine": "pytorch", "precision": "fp32", "batch_size": 1,
             "status": "succeeded", "metrics": metrics("pytorch", 3.0, 336.0)},
            {"run_id": "b", "engine": "tensorrt", "precision": "fp32", "batch_size": 1,
             "status": "succeeded", "metrics": metrics("tensorrt", 1.3, 780.0)},
            {"run_id": "c", "engine": "tensorrt", "precision": "fp16", "batch_size": 1,
             "status": "failed", "metrics": None, "error": "AttributeError: no FP16",
             "log_tail": "Traceback..."},
        ],
        "skipped": [{"engine": "pytorch", "precision": "fp16", "batch_size": 1,
                     "reason": "not measured"}],
    }
    path = tmp_path / "sweep.json"
    path.write_text(json.dumps(payload))
    return path


def test_imported_sweep_is_a_browsable_job_with_its_own_environment(client, tmp_path):
    summary = import_sweep(sweep_file(tmp_path))
    assert summary["succeeded"] == 2
    assert summary["gpu"] == "Tesla T4"
    # The recommendation is computed here, from the imported numbers.
    assert summary["recommended"] == "tensorrt/fp32/bs1"

    report = client.get(f"/api/v1/benchmarks/{summary['job_id']}/report").json()
    assert report["job"]["status"] == "succeeded"
    assert report["job"]["progress"] == {
        "total": 3, "pending": 0, "running": 0, "succeeded": 2, "failed": 1
    }
    # The measuring machine travels with the results: a number is only comparable
    # against others taken on the same hardware and library stack.
    assert report["environment"]["gpu_name"] == "Tesla T4"
    assert report["environment"]["tensorrt_version"] == "11.5.0.63"
    assert report["skipped"][0]["reason"] == "not measured"

    failed = [r for r in report["runs"] if r["status"] == "failed"]
    assert failed[0]["error"].startswith("AttributeError")

    chosen = [r for r in report["runs"] if r["engine"] == "tensorrt" and r["status"] == "succeeded"]
    assert chosen[0]["warnings"] == ["throttling: power cap"]
    assert chosen[0]["latency_p99_ms"] == 1.3


def test_series_survive_the_round_trip(client, tmp_path):
    summary = import_sweep(sweep_file(tmp_path))
    report = client.get(f"/api/v1/benchmarks/{summary['job_id']}/report").json()
    run_id = next(r["id"] for r in report["runs"] if r["status"] == "succeeded")
    detail = client.get(f"/api/v1/runs/{run_id}").json()
    assert len(detail["latencies_ms"]) == 10
    assert detail["telemetry"]["util_pct"] == [90, 95]
