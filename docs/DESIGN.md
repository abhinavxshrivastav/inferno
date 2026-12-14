# Design

## The shape of the problem

Benchmarking inference is not a compute problem, it is a *coordination* problem:

- the work is slow (minutes), crash-prone (VRAM exhaustion, driver faults) and can only
  run where the GPU is;
- the thing that renders results should be reachable from anywhere, cheap to host, and
  should keep working when the GPU machine is asleep;
- the measurements must be reproducible, which means recording the environment with every
  number.

That splits the system in two.

```
┌──────────── Control plane - no GPU, deployable on a free tier ───────────────────┐
│  React dashboard ──HTTP──▶ FastAPI ──SQLAlchemy──▶ PostgreSQL / SQLite           │
│                               ▲   (benchmark_jobs doubles as the queue)          │
└───────────────────────────────│───────────────────────────────────────────────────┘
                                │ HTTPS, outbound only: claim / heartbeat / results
┌──────────── Data plane - wherever the GPU is ────────────────────────────────────┐
│  Worker agent ──spawn──▶ run subprocess (one per config, fresh CUDA context)     │
│                            ├─ engine adapter: PyTorch | ONNX Runtime | TensorRT  │
│                            ├─ harness: warmup → latency phase → throughput phase │
│                            ├─ NVML sampler thread                                │
│                            └─ fidelity vs the FP32 reference                     │
│  Artifact cache: ONNX exports + TensorRT engines, content-addressed              │
└────────────────────────────────────────────────────────────────────────────────────┘
```

## Layers

| Layer | Depends on | Why it is separate |
|---|---|---|
| `core/` | numpy, pydantic | The measurement protocol. No web, no DB, no GPU imports at module level - so it can be unit-tested on any machine. |
| `engines/` | torch / onnxruntime / tensorrt (lazily) | One adapter per runtime behind one interface. Adding torch.compile or OpenVINO is one file. |
| `models/` | torch, onnx | Zoo, ONNX export with a parity check, content-addressed artifact cache. |
| `recommend/` | nothing | Pure functions: constraints → feasible set → Pareto frontier → ranked answer. Trivially testable, which matters because this is the part users act on. |
| `db/`, `api/` | sqlalchemy, fastapi | Control plane. Never imports an ML library. |
| `worker/` | httpx + everything above | The only component that touches a GPU. |
| `frontend/` | react | Reads the API; has no logic of its own beyond formatting. |

`cli.py` binds them: `inferno env | zoo | bench | api | worker`. The CLI path and the
worker path share `core/`, so a number obtained from the terminal is the number the
dashboard would have recorded.

## Decisions

### The API never runs inference
GPU work is slow and kills processes. Keeping it out of the request path means the API
stays responsive, can be deployed where there is no GPU, and a segfault in TensorRT costs
one row rather than the website.

### Pull-based workers
The worker polls the API; the API never calls the worker. A laptop behind NAT can serve a
dashboard hosted in the cloud with no inbound connectivity, no port forwarding, no VPN -
the same model as GitHub Actions self-hosted runners. Adding a second GPU means starting
a second worker.

### PostgreSQL as the queue (`FOR UPDATE SKIP LOCKED` + lease)
Honest sizing first: a GPU runs one benchmark at a time, so the queue's job is
correctness under crashes, not throughput. A table gives that in one place:

```sql
UPDATE benchmark_jobs SET status='running', worker_id=:w,
       lease_expires_at = now() + interval '2 minutes'
WHERE id = (SELECT id FROM benchmark_jobs
            WHERE status='queued' OR (status='running' AND lease_expires_at < now())
            ORDER BY priority DESC, created_at
            LIMIT 1 FOR UPDATE SKIP LOCKED)
```

`SKIP LOCKED` lets a second worker step over a row that is already being claimed instead
of blocking. The **lease** is what makes failure boring: a worker that dies stops
heartbeating, the lease expires, the next claim picks the job up and resets the runs that
were in flight. Job state and results live in the same transactional store, so a worker
cannot post a result for a job it no longer owns.

*When this stops being the right answer:* many consumers of different kinds, fan-out to
other systems, or thousands of jobs per second. Then a broker earns its keep.

### One process per run
See [METHODOLOGY.md](METHODOLOGY.md) §1. This is a measurement requirement first and a
reliability feature second.

### SQLite locally, PostgreSQL in deployment
Same ORM, same schema (String(32) ids and JSON columns rather than Postgres-specific
types). Tests need no infrastructure; `SKIP LOCKED` simply is not emitted on SQLite,
which is safe there because it serialises writers anyway. WAL mode and a busy timeout are
set on connect so the worker can poll while the API writes.

### Idempotent result submission
`PUT /worker/runs/{id}` - a worker that posts a result and then loses the connection
retries the same call, and the second attempt overwrites instead of duplicating.

### The matrix is expanded at submit time
Progress is `7/24` from the first second, unsupported combinations are explained rather
than dropped, and a worker that dies is replaced without losing the plan.

### ONNX in, no pickles
`torch.load` unpickles, and unpickling executes arbitrary code. Uploads are ONNX only
(a data format), plus curated zoo models by name.

### Content-addressed artifacts
ONNX exports and TensorRT engines are cached under a key built from everything that
affects the bytes: for an engine that is the ONNX hash, precision, shape profile,
TensorRT version, GPU name and workspace size. A stale artifact can never be silently
reused, because any change to an input changes the key. TensorRT engines are *not*
portable across GPU architectures or TRT versions - this is the mechanism that keeps that
fact from becoming a wrong number.

### Charts follow a validated categorical palette
Series colour follows the entity (which runtime + precision), never its rank in the
current sort, so filtering never repaints the survivors. Hues are assigned in a fixed,
CVD-validated order and never cycled; the dark-mode values are their own steps chosen
against the dark surface. Every chart is backed by the same numbers in an exact table.

## Data model

See [`db/models.py`](../src/inferno/db/models.py). The shape is
`model → benchmark_job → run → run_series`, plus deduplicated `environments`, `workers`
and `recommendations`.

Two choices worth defending:

- **Typed columns for what you filter, sort and chart on; JSON for what keeps changing.**
  Latency and throughput are columns; the spec, the environment fingerprint and engine
  build details are JSON. Putting latency in JSON would make "every ResNet-50 p99 on this
  driver" a full scan.
- **`run_series` is a separate table** holding per-iteration latencies and the telemetry
  timeline as arrays - one row per run, not one row per sample. A 24-run sweep would
  otherwise write ~100k rows nobody queries individually, and the `runs` table stays small
  enough to stay hot.

## What is deliberately missing in v1

No authentication beyond a worker token, no multi-tenancy, no live streaming of progress
(the dashboard polls), no autoscaling. Those are all real features - and all of them would
have been cheaper to build than the measurement protocol, which is the reason the project
exists.
