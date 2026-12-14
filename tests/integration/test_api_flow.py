"""End-to-end control-plane flow, with no GPU and no real measurements.

The metrics posted here are SYNTHETIC fixtures with obviously made-up values. They exist
to exercise submit -> claim -> result -> complete -> report, never to stand in for a
benchmark result.
"""

from __future__ import annotations

from datetime import timedelta

from inferno.db.models import BenchmarkJob, Run, utcnow
from inferno.db.session import session_scope


def synthetic_metrics(engine: str, precision: str, bs: int, p99: float, tput: float) -> dict:
    return {
        "engine": engine,
        "precision": precision,
        "batch_size": bs,
        "device": "cpu",
        "build_time_ms": 1234.0,
        "cache_hit": False,
        "latency": {
            "count": 100,
            "mean_ms": p99 * 0.8,
            "std_ms": 0.2,
            "cv": 0.01,
            "min_ms": p99 * 0.7,
            "p50_ms": p99 * 0.75,
            "p90_ms": p99 * 0.9,
            "p95_ms": p99 * 0.95,
            "p99_ms": p99,
            "max_ms": p99 * 1.1,
        },
        "throughput_items_s": tput,
        "gpu_mem_delta_mb": 1000.0,
        "fidelity": {"cosine": 1.0, "max_abs_err": 0.0, "mean_abs_err": 0.0, "top1_agreement": 1.0},
        "warnings": [],
        "latency_samples_ms": [p99 * 0.75] * 100,
        "telemetry": {"t_ms": [0, 10], "util_pct": [90, 95]},
        "per_repeat": [],
    }


def register_model(client) -> str:
    resp = client.post("/api/v1/models", json={"zoo_name": "resnet18", "pretrained": False})
    assert resp.status_code == 201, resp.text
    return resp.json()["id"]


def submit_job(client, model_id: str) -> dict:
    resp = client.post(
        "/api/v1/benchmarks",
        json={
            "model_id": model_id,
            "engines": ["pytorch", "onnxruntime"],
            "precisions": ["fp32", "fp16"],
            "batch_sizes": [1, 8],
            "device": "cpu",
            "constraints": {"objective": "throughput", "min_cosine": 0.99},
        },
    )
    assert resp.status_code == 202, resp.text
    return resp.json()


def register_worker(client, auth, name="test-worker") -> str:
    resp = client.post(
        "/api/v1/worker/register",
        json={
            "name": name,
            "device": "cpu",
            "environment": {"fingerprint_hash": "abc123", "os": "test"},
        },
        headers=auth,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["id"]


def test_zoo_is_listed(client):
    names = {m["name"] for m in client.get("/api/v1/zoo").json()}
    assert {"resnet18", "resnet50"} <= names


def test_submit_expands_the_matrix_and_explains_skips(client):
    model_id = register_model(client)
    created = submit_job(client, model_id)
    # 2 engines x 2 precisions x 2 batch sizes, minus fp16 which is GPU-only.
    assert created["run_count"] == 4
    assert any("fp16" in s["reason"] for s in created["skipped"])

    job = client.get(f"/api/v1/benchmarks/{created['job_id']}").json()
    assert job["status"] == "queued"
    assert job["progress"] == {"total": 4, "pending": 4, "running": 0, "succeeded": 0, "failed": 0}


def test_worker_endpoints_require_a_token(client):
    assert client.post("/api/v1/worker/claim", params={"worker_id": "x"}).status_code == 401


def test_claim_returns_204_when_there_is_no_work(client, auth):
    worker_id = register_worker(client, auth)
    resp = client.post("/api/v1/worker/claim", params={"worker_id": worker_id}, headers=auth)
    assert resp.status_code == 204


def test_full_lifecycle_produces_a_recommendation(client, auth):
    model_id = register_model(client)
    job_id = submit_job(client, model_id)["job_id"]
    worker_id = register_worker(client, auth)

    claim = client.post("/api/v1/worker/claim", params={"worker_id": worker_id}, headers=auth)
    assert claim.status_code == 200
    body = claim.json()
    assert body["job_id"] == job_id
    assert len(body["runs"]) == 4
    assert body["model"]["name"] == "resnet18"

    # ONNX Runtime is twice as fast in this fixture; batch 8 has the best throughput.
    speeds = {"pytorch": (20.0, 50.0), "onnxruntime": (10.0, 100.0)}
    for plan in body["runs"]:
        client.post(f"/api/v1/worker/runs/{plan['id']}/start", headers=auth)
        p99, tput = speeds[plan["engine"]]
        metrics = synthetic_metrics(
            plan["engine"], plan["precision"], plan["batch_size"], p99, tput * plan["batch_size"]
        )
        metrics["environment"] = {"fingerprint_hash": "abc123", "os": "test", "torch": "2.x"}
        resp = client.put(
            f"/api/v1/worker/runs/{plan['id']}",
            json={"status": "succeeded", "metrics": metrics},
            headers=auth,
        )
        assert resp.status_code == 200

    done = client.post(
        f"/api/v1/worker/jobs/{job_id}/complete", json={"status": "succeeded"}, headers=auth
    )
    assert done.status_code == 200
    rec = done.json()["recommendation"]
    assert rec["chosen"]["label"] == "onnxruntime/fp32/bs8"

    report = client.get(f"/api/v1/benchmarks/{job_id}/report").json()
    assert report["job"]["status"] == "succeeded"
    assert report["job"]["progress"]["succeeded"] == 4
    assert len(report["runs"]) == 4
    assert report["environment"]["fingerprint_hash"] == "abc123"
    assert report["recommendation"]["chosen"]["label"] == "onnxruntime/fp32/bs8"

    # Re-ranking under a tighter SLO needs no new measurements.
    what_if = client.post(
        f"/api/v1/benchmarks/{job_id}/recommend",
        json={"constraints": {"objective": "latency", "max_p99_ms": 15}},
    ).json()
    assert what_if["chosen"]["engine"] == "onnxruntime"
    assert all(r["label"].startswith("pytorch") for r in what_if["rejected"])


def test_run_detail_includes_the_series(client, auth):
    model_id = register_model(client)
    submit_job(client, model_id)
    worker_id = register_worker(client, auth)
    body = client.post("/api/v1/worker/claim", params={"worker_id": worker_id}, headers=auth).json()
    plan = body["runs"][0]
    client.put(
        f"/api/v1/worker/runs/{plan['id']}",
        json={
            "status": "succeeded",
            "metrics": synthetic_metrics("pytorch", "fp32", 1, 20.0, 50.0),
        },
        headers=auth,
    )
    detail = client.get(f"/api/v1/runs/{plan['id']}").json()
    assert detail["latency_p99_ms"] == 20.0
    assert len(detail["latencies_ms"]) == 100
    assert detail["telemetry"]["util_pct"] == [90, 95]


def test_failed_run_keeps_the_log_tail(client, auth):
    model_id = register_model(client)
    submit_job(client, model_id)
    worker_id = register_worker(client, auth)
    body = client.post("/api/v1/worker/claim", params={"worker_id": worker_id}, headers=auth).json()
    plan = body["runs"][0]
    client.put(
        f"/api/v1/worker/runs/{plan['id']}",
        json={
            "status": "failed",
            "error": "RuntimeError: CUDA out of memory",
            "log_tail": "...tried to allocate 2.00 GiB",
        },
        headers=auth,
    )
    detail = client.get(f"/api/v1/runs/{plan['id']}").json()
    assert detail["status"] == "failed"
    assert "out of memory" in detail["error"]
    assert "2.00 GiB" in detail["log_tail"]


def test_expired_lease_lets_another_worker_take_over(client, auth):
    model_id = register_model(client)
    job_id = submit_job(client, model_id)["job_id"]
    worker_a = register_worker(client, auth, "worker-a")
    first = client.post("/api/v1/worker/claim", params={"worker_id": worker_a}, headers=auth).json()
    plan = first["runs"][0]
    client.post(f"/api/v1/worker/runs/{plan['id']}/start", headers=auth)

    worker_b = register_worker(client, auth, "worker-b")
    # While worker-a still holds the lease, nobody else gets the job.
    blocked = client.post("/api/v1/worker/claim", params={"worker_id": worker_b}, headers=auth)
    assert blocked.status_code == 204

    # Worker A dies: no more heartbeats, so the lease runs out.
    with session_scope() as db:
        job = db.get(BenchmarkJob, job_id)
        job.lease_expires_at = utcnow() - timedelta(minutes=5)

    retry = client.post("/api/v1/worker/claim", params={"worker_id": worker_b}, headers=auth)
    assert retry.status_code == 200
    assert retry.json()["job_id"] == job_id
    with session_scope() as db:
        assert db.get(Run, plan["id"]).status == "pending"  # requeued, not lost
        assert db.get(BenchmarkJob, job_id).worker_id == worker_b

    # ...and worker A's stale heartbeat is rejected.
    stale = client.post(
        f"/api/v1/worker/jobs/{job_id}/heartbeat", params={"worker_id": worker_a}, headers=auth
    )
    assert stale.status_code == 409


def test_cancel_marks_pending_runs_skipped_and_tells_the_worker(client, auth):
    model_id = register_model(client)
    job_id = submit_job(client, model_id)["job_id"]
    worker_id = register_worker(client, auth)
    client.post("/api/v1/worker/claim", params={"worker_id": worker_id}, headers=auth)

    cancelled = client.post(f"/api/v1/benchmarks/{job_id}/cancel").json()
    assert cancelled["status"] == "cancelled"

    beat = client.post(
        f"/api/v1/worker/jobs/{job_id}/heartbeat", params={"worker_id": worker_id}, headers=auth
    ).json()
    assert beat["cancelled"] is True
    assert client.post(f"/api/v1/benchmarks/{job_id}/cancel").status_code == 409


def test_upload_rejects_pickled_checkpoints(client):
    resp = client.post(
        "/api/v1/models/upload",
        files={"file": ("model.pt", b"not really a pickle", "application/octet-stream")},
    )
    assert resp.status_code == 400
    assert "unpickling executes arbitrary code" in resp.json()["detail"]
