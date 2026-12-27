# Inferno, explained from zero

This document assumes you know nothing about the project. It explains what problem it
solves, how every part works, why each technology was chosen over the alternatives, what
it cannot do, and what would be built next. The last section answers the design questions
this project most often raises.

Read it in order the first time. After that, use the contents to jump.

---

## Contents

1. [The problem](#1-the-problem)
2. [What Inferno does](#2-what-inferno-does)
3. [Architecture](#3-architecture)
4. [The measurement core](#4-the-measurement-core)
5. [The engines](#5-the-engines)
6. [Getting a model into a runtime](#6-getting-a-model-into-a-runtime)
7. [The recommender](#7-the-recommender)
8. [The platform: API, queue, worker, dashboard](#8-the-platform)
9. [Technology choices and rejected alternatives](#9-technology-choices-and-rejected-alternatives)
10. [Results and findings](#10-results-and-findings)
11. [Limitations](#11-limitations)
12. [Future scope](#12-future-scope)
13. [Design FAQ](#13-design-faq)
14. [Glossary](#14-glossary)

---

## 1. The problem

### 1.1 Training happens once; inference happens forever

Most ML coursework ends at `model.fit()`. In production that is the beginning. A trained
model is deployed and then runs on every request - thousands or millions of times a day.
Each run occupies a GPU for some milliseconds, and GPUs are rented by the hour. So the
lifetime cost of a model is dominated not by training it but by **serving** it.

Two numbers describe serving performance, and they are not the same thing:

- **Latency** - how long one request takes. What a user feels. Specified as a percentile:
  "p99 under 50 ms" means 99 out of 100 requests finish within 50 ms.
- **Throughput** - how many items per second the system can process. What determines how
  many GPUs you need, and therefore the bill.

They trade off against each other, which is the heart of this project.

### 1.2 The same model has many deployments

Once a model is trained, its weights are fixed, but *how you execute it* is still open:

| Choice | Options | Effect |
|---|---|---|
| **Runtime** | PyTorch, ONNX Runtime, TensorRT | Same maths, very different speed |
| **Precision** | FP32, FP16, INT8 | Lower = faster and smaller, may change predictions |
| **Batch size** | 1, 8, 16, 32, ... | Bigger = more throughput, worse per-request latency |

Three runtimes × three precisions × four batch sizes = **36 valid deployments of one
model**, and the spread between best and worst is several-fold. On our own measurements,
simply switching runtime and precision gave 2.4× the throughput with *identical*
predictions - that is a 2.4× reduction in GPU bill for no accuracy cost.

Most teams pick one by habit or guesswork.

### 1.3 Why they guess: measuring this correctly is hard

There are five traps, and almost every naive benchmark falls into at least one. Inferno
exists to avoid all five, and this is the intellectual core of the project.

**Trap 1 — GPU calls are asynchronous.**
When you call a model on the GPU, the function returns almost immediately. It has only
*queued* the work; the GPU runs it later. So this code:

```python
t0 = time.perf_counter()
output = model(x)
t1 = time.perf_counter()     # WRONG
```

measures how long it took to *submit* the work, not to do it. You get an impossibly fast
number - a "0.1 ms ResNet-50". The fix is to block until the GPU has actually finished
(`torch.cuda.synchronize()`) before stopping the clock.

**Trap 2 — the first iterations are not the steady state.**
Iteration one pays for CUDA context creation (hundreds of MB, can take seconds), lazy
kernel loading, cuDNN searching for the fastest convolution algorithm, memory allocator
growth, and the GPU ramping up from idle clock speeds. Including those inflates the
average and destroys the tail. The fix is **warmup**: run and discard a few dozen
iterations first.

**Trap 3 — "FP32" is often secretly TF32.**
On NVIDIA GPUs from Ampere onward, PyTorch and TensorRT default to **TF32** for
convolutions and matrix multiplies - a format with FP32's range but only 10 bits of
mantissa, executed on Tensor Cores. It is faster than true FP32. So an uncontrolled "FP32
baseline" is already partly optimised, and every speedup you report against it is
*understated*. Inferno sets this flag explicitly in all three runtimes rather than
inheriting whatever the default happens to be.

**Trap 4 — runtimes hoard GPU memory.**
PyTorch's caching allocator keeps freed blocks so the next allocation is fast. ONNX
Runtime keeps an arena per session. TensorRT holds its engine and scratch space. If you
measure three runtimes in one process, the second one's "peak memory" includes whatever
the first refused to release, and the third looks worst of all - purely because of the
order you ran them in.

**Trap 5 — "GPU utilisation" does not mean what it looks like.**
`nvidia-smi`'s utilisation figure is the percentage of *time* during which at least one
kernel was running. It is not a measure of how much of the GPU's capacity you used. A
single tiny kernel looping forever reads 100%. Read it as "was the GPU idle?", never as
"was the GPU being used efficiently?".

### 1.4 And one more thing: speed that changes the answer is not speed

FP16 and INT8 are faster because they throw away numeric precision. Usually that is
harmless; sometimes it changes predictions. A benchmark that reports only speed can
recommend a configuration that is faster *and wrong*. So every measurement must be paired
with a check that the output did not change.

---

## 2. What Inferno does

Inferno takes a model and answers: **"What is the best way to deploy this, and how do you
know?"**

```
                   ┌──────────────── for every combination ────────────────┐
   your model ───▶ │  engine × precision × batch size, each in its own     │
                   │  process, with warmup, synchronised timing and        │
                   │  GPU telemetry                                        │
                   └───────────────────────────┬───────────────────────────┘
                                               ▼
                 latency p50/p99 · throughput · GPU memory · utilisation
                 clocks · power · output fidelity against FP32
                                               │
      your constraints ───▶ feasible set ───▶ Pareto frontier ───▶ ranked answer
      (p99 ≤ 20 ms, cosine ≥ 0.999, …)                              + reasoning
```

Concretely, you run one command:

```bash
inferno bench resnet50 --engines pytorch,onnxruntime,tensorrt \
                       --precisions fp32,fp16 --batch-sizes 1,8,16,32
```

and get a table of 24 measured configurations, each checked for correctness, plus a
recommendation such as *"use TensorRT FP16 at batch 16 - 4.1× the throughput of the
PyTorch FP32 baseline, p99 still under your 20 ms limit, top-1 agreement 99.8%"*, with the
rejected alternatives and the reason each was rejected.

---

## 3. Architecture

### 3.1 The two planes

```
┌─ CONTROL PLANE ── runs anywhere, never touches a GPU ───────────────────────┐
│                                                                             │
│   React dashboard ──HTTP──▶ FastAPI ──SQLAlchemy──▶ PostgreSQL / SQLite     │
│                                 ▲       (the jobs table IS the queue)       │
└─────────────────────────────────│───────────────────────────────────────────┘
                                  │  HTTPS, outbound only:
                                  │  register → claim → heartbeat → results
┌─ DATA PLANE ── the machine with the GPU ────────────────────────────────────┐
│                                                                             │
│   Worker agent ──spawn──▶ one subprocess per run                            │
│                            ├─ engine adapter (PyTorch | ORT | TensorRT)     │
│                            ├─ timing harness                                │
│                            ├─ NVML telemetry sampler                        │
│                            └─ fidelity check against FP32                   │
│   Artifact cache: ONNX exports + TensorRT engines, content-addressed        │
└─────────────────────────────────────────────────────────────────────────────┘
```

**Why split them?** Three reasons:

1. **A benchmark takes minutes.** If the API ran it, the HTTP request would hang and the
   server would be blocked. Instead, submitting returns `202 Accepted` with a job id.
2. **The API should not need a GPU.** It can be deployed on any cheap host while the
   GPU sits wherever GPUs are available.
3. **GPU work crashes.** Out of memory, driver faults, a TensorRT build that exhausts
   VRAM. That must not take down the web service.

This split turned out to matter in practice: the laptop's GPU died mid-project, and
measurements moved to a borrowed cloud GPU **with no code changes at all**.

### 3.2 Pull, not push

The worker *polls* the API for work. The API never calls the worker.

This means the GPU machine needs no public IP, no open inbound port and no tunnel - it
only makes outbound HTTPS calls. A GPU behind a home router, or inside a Kaggle notebook,
can serve a dashboard hosted anywhere. Adding a second GPU means starting a second worker;
nothing needs reconfiguring. This is exactly how GitHub's self-hosted CI runners work.

### 3.3 The life of a benchmark job

1. **Submit.** `POST /api/v1/benchmarks` with a model id and a sweep specification.
2. **Expand.** The API turns the spec into the concrete matrix *immediately* and writes
   one `runs` row per cell, status `pending`. Combinations that cannot run (TensorRT on
   CPU, FP16 on CPU) are stored with the reason they were skipped. Returns `202`.
   *Why expand now rather than on the worker?* Progress is `7/24` from the first second,
   skipped cells are explained up front, and if the worker dies the plan survives.
3. **Claim.** A worker asks for work. One job is atomically assigned to it with a
   **lease** - a deadline by which it must check in again.
4. **Reference pass.** Before anything is compared, the worker produces the FP32 reference
   outputs for each batch size, using the same seeded input every engine will get.
5. **Run.** For each cell, the worker spawns a fresh process, which prepares the engine,
   warms up, measures, samples telemetry, compares outputs to the reference, and writes a
   result file. The parent posts it back with `PUT` (idempotent, so a retry after a
   network blip overwrites rather than duplicating).
6. **Heartbeat.** A background thread extends the lease every 30 seconds, because a
   single TensorRT build can outlive the 2-minute lease.
7. **Complete.** The worker finalises the job; the API computes and stores the
   recommendation.
8. **Read.** The dashboard polls `GET /benchmarks/{id}/report`.

If the worker dies at step 5, its lease expires, the next worker to ask picks the job up,
and any run left mid-flight is reset to `pending`. Nothing is lost and nothing is
duplicated.

---

## 4. The measurement core

Everything in `src/inferno/core/` is pure measurement logic: no web framework, no
database, and no GPU libraries imported at module load. That separation is what lets the
API run on a machine with none of the ML stack installed.

### 4.1 `config.py` — the vocabulary

Defines the typed objects everything else passes around, using **Pydantic** (runtime
validation plus JSON round-tripping, which matters because a `RunConfig` is serialised and
handed to a fresh process):

- `Precision` — `fp32`, `tf32`, `fp16`, `int8`. Note `fp32` means **strict** FP32 with
  TF32 explicitly disabled; `tf32` is a separate, honest option.
- `EngineName` — `pytorch`, `onnxruntime`, `tensorrt`.
- `ModelRef` — how a subprocess finds the model: a zoo name, or a path to an ONNX file,
  plus the input shape *without* the batch dimension.
- `RunConfig` — one cell of the matrix: model, engine, precision, batch size, plus the
  measurement protocol parameters (warmup, iterations, repeats, timeout, seed).
- `BenchmarkSpec` — the whole sweep, which `matrix.expand()` turns into `RunConfig`s.
- `Constraints` — what "best" means to this user: `max_p99_ms`, `max_memory_mb`,
  `min_cosine`, `objective`, `gpu_hourly_usd`. Note this drives only the *recommendation*,
  never the measurement.

### 4.2 `matrix.py` — expanding the sweep

Produces two lists: the runnable configurations and the **skipped** ones with reasons
("TensorRT does not support device=cpu", "model was uploaded as ONNX; there is no PyTorch
graph to run"). Showing a skip is better than silently returning a smaller table.

It also **interleaves the run order** using a seeded shuffle. Why: a GPU heats up during a
sweep, so later runs are slower. If you ran all PyTorch configs then all TensorRT configs,
thermal drift would systematically penalise TensorRT. Shuffling spreads that bias across
engines; seeding keeps it reproducible.

### 4.3 `harness.py` — the timing protocol

**This file is the product.** Three phases, in this order:

**Phase 1 — Warmup.** Run until both a minimum iteration count *and* a minimum wall-clock
duration are satisfied (default 50 iterations or 2 seconds). Absorbs trap 2.

**Phase 2 — Latency.** Time every iteration individually:

```python
t0 = time.perf_counter_ns()
engine.infer()
engine.sync()          # ← without this you time the launch, not the work
samples.append((time.perf_counter_ns() - t0) / 1e6)
```

Done `repeats` times (default 3) × `iters` (default 300) = 900 samples, from which come
p50/p90/p95/p99, mean, standard deviation and the coefficient of variation. This models
**one request at a time**, which is what a latency SLO is written against. MLPerf, the
industry-standard benchmark suite, calls this the *SingleStream* scenario.

**Phase 3 — Throughput.** Queue many iterations back to back and synchronise **once** at
the end:

```python
t0 = time.perf_counter()
for _ in range(throughput_iters):
    engine.infer()      # no sync inside the loop
engine.sync()
```

Letting the CPU run ahead of the GPU is exactly what a batching server does, and it is the
only way to see the GPU's real ceiling. Syncing per iteration would leave the GPU idle
between launches and understate throughput. MLPerf calls this *Offline*.

**Why both phases?** Their ratio is diagnostic. If single-request latency is much larger
than the per-iteration time when requests are pipelined, the GPU was *waiting on the CPU* -
the model is launch-overhead-bound, not compute-bound. Inferno computes
`launch_overhead_ratio` and warns above 1.5.

### 4.4 `runner.py` — one run, one process

Every cell of the matrix executes in a **freshly spawned process**. This solves trap 4:
a new process gets a new CUDA context and a clean device-memory baseline, so the memory
number means something regardless of what ran before it.

It also gives crash isolation. A TensorRT build that exhausts VRAM can kill the process;
here that costs one failed row in the table instead of the whole sweep.

Implementation details worth knowing:

- **`spawn`, not `fork`.** CUDA state does not survive `fork` - the child inherits a
  broken context. `spawn` starts a clean interpreter.
- **Output is redirected at the file-descriptor level** (`os.dup2`), not by reassigning
  `sys.stdout`. Native libraries (TensorRT's builder, ONNX Runtime, CUDA) write directly to
  file descriptors 1 and 2, so Python-level redirection would miss exactly the output you
  need when something fails.
- **The child writes a result file** rather than returning through a pipe. Large payloads
  through `multiprocessing` queues can deadlock at exit; a file cannot, and it leaves
  artefacts to inspect afterwards.
- **Failures are data, not exceptions.** The child catches everything and records
  `status: failed` with the traceback. The parent additionally handles the cases where no
  file appears at all: a timeout, or a hard crash (a negative exit code means killed by a
  signal; `-9` typically means the OS ran out of host memory).

The same module also computes **warnings** that decide whether a number is trustworthy:
coefficient of variation above 5%, throttle reasons reported by the driver, SM clocks
falling more than 15% during the run, the GPU not being idle beforehand, and the
launch-bound ratio above.

### 4.5 `telemetry.py` — what the GPU was doing

A background thread samples **NVML** (the library behind `nvidia-smi`) every ~20 ms during
the measured phases: utilisation, memory used, SM clock, temperature, power draw and
throttle reasons.

Two deliberate decisions:

- **Device-level memory, not per-process.** Per-process accounting is unavailable under
  WSL2, and each framework reports only its own allocations. Instead Inferno records
  device memory before the process touches CUDA, and subtracts. That delta includes the
  CUDA context, which is honest - a real deployment pays for it too.
- **Unsupported metrics are `None`, never zero.** Power and clocks are not readable on all
  platforms. Recording zero would silently drag averages down; `None` is excluded.

### 4.6 `stats.py` — percentiles, and why not the mean

Latency is right-skewed: mostly fast, occasionally slow. One stalled iteration barely moves
the mean but is exactly what a user with a p99 SLO experiences. There is a unit test that
encodes this: 95 iterations at 10 ms and 5 at 500 ms give a mean under 40 ms - "average
latency is fine" - while p99 is above 400 ms.

Also reported: the **coefficient of variation** (standard deviation ÷ mean), a single
number for "how noisy was this run". Above 5%, Inferno flags the run rather than
presenting it as fact.

### 4.7 `fidelity.py` — did the answer change?

Full task accuracy needs a labelled dataset per model. Instead, the default check is
*fidelity against the FP32 reference*, which works for any model with no labels at all:

- **cosine similarity** of the output tensors - overall agreement;
- **maximum absolute error** - the worst single element, which catches rare blow-ups an
  average hides;
- **top-1 agreement** for classifiers - how often `argmax` still picks the same class.
  This is the one that matters: outputs can drift slightly while every prediction stays
  identical.

The recommender can then reject a configuration for being *wrong* rather than slow. That
is the difference between a benchmark and a benchmark you can act on.

### 4.8 `env.py` — the fingerprint

A benchmark number without its environment is a rumour. Every run records OS, CPU, whether
it is WSL, GPU name, driver version, compute capability, and the versions of torch, CUDA,
cuDNN, ONNX Runtime and TensorRT - hashed into a short `fingerprint_hash`.

This makes "ResNet-50 got 12% slower" traceable to a driver upgrade rather than to your
code, and it is what allows results measured on a borrowed GPU to be published honestly.

---

## 5. The engines

### 5.1 One interface, three implementations

```python
class InferenceEngine(ABC):
    def prepare(self)      -> PrepareInfo   # export/build/load: the one-off deploy cost
    def set_input(self, batch)              # stage one batch on the device
    def infer(self)                         # enqueue exactly one forward pass
    def sync(self)                          # block until the device has finished
    def fetch_outputs(self) -> np.ndarray   # for the fidelity check
```

The split is what makes the comparison *fair*:

- `prepare()` is measured but never mixed into latency, because building a TensorRT engine
  takes minutes and is paid once at deploy time, not per request.
- `set_input()` happens **outside** the timed loop and leaves the batch resident on the
  GPU, so no engine is charged for host-to-device copies that another avoids.
- `infer()` and `sync()` are separate, which is what makes both the latency phase and the
  throughput phase expressible.

Any runtime that cannot honour that contract does not belong in the comparison.

### 5.2 PyTorch — the baseline

The "did you even try?" reference point. Everything else is measured relative to it.

Measured honestly means: `model.eval()` (so BatchNorm and Dropout behave as at inference),
`torch.inference_mode()` (no autograd bookkeeping), `cudnn.benchmark = True` (let cuDNN
autotune its convolution algorithms - the warmup absorbs the search cost), and TF32
explicitly set according to the requested precision.

One subtlety: `inference_mode()` is entered once in `prepare()` and held, not entered per
call. Re-entering a context manager inside a loop measuring sub-millisecond operations adds
measurable Python overhead to the thing being measured.

### 5.3 ONNX Runtime — the portable middle ground

**What ONNX is.** A file format describing a model as a *graph*: nodes (operators like
Conv, Relu, MatMul), initializers (the weights), and typed inputs and outputs, versioned by
"opset". Its purpose is to decouple the training framework from the serving runtime -
export once, run on ONNX Runtime, TensorRT, OpenVINO, CoreML or a phone.

**ONNX Runtime** executes that graph, with pluggable *execution providers* (CPU, CUDA,
TensorRT, DirectML…). It applies graph-level optimisations such as operator fusion and
constant folding.

Two traps this adapter exists to avoid:

1. **Silent CPU fallback.** If the CUDA libraries cannot be loaded, ORT logs a warning and
   runs the entire graph on the CPU. Nothing fails - you simply publish a CPU benchmark
   labelled as a GPU one. Inferno asserts that the active provider is CUDA and **raises**
   otherwise. (It also preloads the CUDA libraries and retries once, because on pip-based
   installs the libraries often live inside torch's `nvidia-*` wheels where ORT does not
   look. This actually happened on Kaggle.)
2. **Hidden host copies.** `session.run(...)` with a NumPy array copies input to the GPU
   and output back on *every* call. That is legitimate to measure, but it is not what the
   PyTorch adapter measures. Inferno uses **I/O binding** to keep tensors on the device, so
   the compared number is compute only.

### 5.4 TensorRT — the compiler

**Mental model:** ONNX is source code; a TensorRT *engine* (`.plan`) is a binary compiled
for one GPU architecture and one TensorRT version.

**Build phase** (minutes): parse the ONNX, then the builder
- **fuses layers** - Conv + BatchNorm + ReLU become one kernel, so intermediate results
  never travel to VRAM and back;
- **autotunes kernels** - it times several candidate implementations ("tactics") for each
  layer *on your actual GPU* and keeps the fastest;
- plans memory reuse and folds constants.

**Runtime phase:** deserialise the engine, create an execution context, bind device
buffers, and `execute_async_v3` on a CUDA stream.

Consequences encoded in the code:

- **Engines are not portable.** Tied to the GPU architecture and TensorRT version. The
  cache key is therefore a hash of (ONNX content, precision, shape profile, TensorRT
  version, GPU name, workspace size).
- **A timing cache** is persisted so rebuilds skip most of the tactic search.
- **Build time is reported separately**, because it is a real deployment cost.
- **Dynamic shapes need an optimization profile** (min/opt/max batch). Inferno defaults to
  one engine per batch size - fastest at every point, more builds - and can optionally
  build a single shared-profile engine so you can *measure* that trade-off.
- Device buffers are plain **torch CUDA tensors**, so no `pycuda` dependency is needed.

**Strong typing (TensorRT 11).** Older TensorRT was *weakly typed*: you gave it an FP32
graph plus a "FP16 allowed" flag and the builder decided per layer what to downcast.
TensorRT 11 removed those flags. A network is now built **strongly typed** from a graph
that declares its own dtypes. So Inferno hands TensorRT the *same FP16 ONNX graph that ONNX
Runtime gets* - which is a strictly better comparison, because both engines then execute
identical arithmetic rather than each applying its own downcasting policy.

**Do not confuse** TensorRT (a library inside your process), **Triton Inference Server** (a
server process that hosts models from many backends and adds dynamic batching), and
**OpenAI Triton** (an unrelated GPU kernel language with an unfortunate name clash).

---

## 6. Getting a model into a runtime

`models/export.py` converts PyTorch → ONNX, and this is where most "my numbers are wrong"
bugs are born. Protections:

- **The batch dimension is marked dynamic**, so one export serves the whole batch sweep.
- **Validation.** `onnx.checker` plus a **numerical parity test**: run the PyTorch model
  and the exported graph on the same input and compare. An export that does not reproduce
  PyTorch is not a faster model, it is a *different* model, and Inferno refuses to
  benchmark it.
- **Two exporters.** The modern dynamo exporter (`torch.export`-based, traces symbolically)
  with a fallback to the legacy TorchScript tracer, and the one actually used is recorded
  with the artifact - because tracing freezes data-dependent control flow, which changes
  the graph.
- **Exports are made self-contained.** The dynamo exporter writes a small graph plus a
  separate `.onnx.data` weights file. Inferno folds the weights back inline. (This caused a
  real bug - see §10.2.)
- **FP16 conversion keeps FP32 inputs and outputs** (`keep_io_types=True`), inserting Cast
  nodes at the boundary. That way every engine receives the identical float32 batch and
  only the internal compute precision differs.

**The model zoo is curated, not arbitrary**, for two reasons:

- **Security.** Accepting uploaded `.pt` checkpoints would mean calling `torch.load` on
  attacker-controlled data, and unpickling executes arbitrary code. That is remote code
  execution as a feature. Users bring a zoo name or an **ONNX file** (a data-only format).
- **Reliability.** Every zoo model is known to export cleanly and build in TensorRT, so a
  failure points at your code rather than at an exotic operator.

The five models cover different workload shapes: a small and a large CNN, a mobile CNN
(cheap FLOPs, often launch-bound at batch 1), a modern CNN, and a vision transformer
(matmul-heavy - the Tensor Core best case).

---

## 7. The recommender

### 7.1 Rule-based, deliberately

A recommendation you cannot audit is worthless in an infrastructure tool. Every answer
comes with the numbers behind it, the baseline it was compared against, and the list of
what was rejected and why. There is no learned model here, and that is a design decision,
not a limitation.

### 7.2 Step 1 — feasibility

Filter by the user's constraints: p99 limit, memory limit, minimum cosine similarity,
minimum top-1 agreement. Each rejection keeps its reason ("p99 40.00 ms > limit 25 ms").

### 7.3 Step 2 — the Pareto frontier

There is no single "best" configuration because the objectives conflict: a bigger batch
raises throughput *and* raises per-request latency *and* uses more memory.

A configuration is **dominated** if some other configuration is at least as good on every
objective and strictly better on at least one. Dominated configurations can be discarded
without knowing anything about the user's preferences. What remains - the **Pareto
frontier** - is the set of genuine trade-offs.

Inferno computes this over (minimise p99, maximise throughput, minimise memory) with a
straightforward O(n²) dominance test. That is a deliberate choice: n is the size of a sweep
(tens), and the naive version is obviously correct; the clever sweep-line algorithm only
pays off in two dimensions and at much larger n.

One refinement found during testing: if an objective is missing for every candidate (GPU
memory is unavailable on a CPU run), that axis is dropped rather than emptying the frontier.

### 7.4 Step 3 — ranking and explaining

Within the frontier, rank by the user's stated objective - throughput, latency, memory or
cost. Cost is:

```
USD per 1M inferences = GPU price per hour ÷ (items per second × 3600) × 1,000,000
```

which is how a 2× throughput win becomes a halved serving bill.

The output includes the chosen configuration, the lowest-latency and lowest-memory
alternatives, the full frontier, the rejections, and a plain-English rationale that
compares against the PyTorch FP32 baseline at the same batch size.

Because this is pure computation over stored measurements, the dashboard offers a
**what-if**: change your SLO and re-rank instantly, with no GPU work at all.

---

## 8. The platform

### 8.1 Database schema

Seven tables: `models`, `environments`, `workers`, `benchmark_jobs`, `runs`, `run_series`,
`recommendations`.

Three decisions worth defending:

- **Typed columns for anything you filter, sort or chart** (latency, throughput, memory);
  **JSON for shapes that will keep changing** (the spec, the environment blob). Putting
  latency in JSON would make "show me every ResNet-50 p99 on this driver" a full scan.
- **`run_series` is a separate table** holding the per-iteration samples and the telemetry
  timeline, as arrays - one row per run, not one row per sample. A 24-run sweep would
  otherwise write ~100,000 rows nobody queries individually, and it keeps the `runs` table
  small enough to stay cached for list views.
- **String ids rather than a native UUID type**, so the identical schema runs on SQLite
  (tests, laptop) and PostgreSQL (deployment).

### 8.2 The queue is a table, not a broker

The core of it:

```sql
UPDATE benchmark_jobs SET status='running', worker_id=:w,
       lease_expires_at = now() + interval '2 minutes'
WHERE id = (SELECT id FROM benchmark_jobs
            WHERE status='queued'
               OR (status='running' AND lease_expires_at < now())
            ORDER BY priority DESC, created_at
            LIMIT 1 FOR UPDATE SKIP LOCKED)
```

`FOR UPDATE SKIP LOCKED` is PostgreSQL's built-in work-queue primitive: the claimed row is
locked for the transaction and other workers **skip** it instead of blocking.

**Why not Celery, Redis or Kafka?** Because the honest answer to "how many jobs per second
does this need?" is *fewer than one* - a GPU runs one benchmark at a time. The queue's job
is correctness under crashes, not throughput. Postgres already holds the results
transactionally, so there is no second source of truth and one fewer service to run. The
calculus changes with many workers of different kinds or fan-out to other consumers, and
saying *when* you would switch is the mark of understanding the trade-off rather than
reciting it.

**The lease** is the interesting half. A worker that dies - VRAM exhaustion, a driver hang,
a closed laptop lid - stops heartbeating; its lease expires; the next claim picks the job
up and resets its in-flight runs to `pending`.

### 8.3 API design

REST under `/api/v1`, FastAPI with Pydantic schemas and auto-generated OpenAPI docs.
Public read endpoints (zoo, models, benchmarks, report, runs, environments, plus the
what-if `recommend`), and a separate token-protected `/worker/*` group - a different trust
boundary, which is what makes a public read-only demo possible.

Notable choices: `202 Accepted` plus polling rather than a hanging request; `PUT` for run
results so retries are idempotent; and cancel implemented as a flag the worker observes on
its next heartbeat, rather than trying to kill a remote process.

### 8.4 The worker agent

Register (sending the environment fingerprint) → claim → for each run: spawn, measure, post
→ complete. Two details that matter: heartbeats run on **their own thread**, because a
single TensorRT build can take longer than the lease; and a failed result upload is retried
once, which is safe precisely because the endpoint is idempotent.

### 8.5 The dashboard

React + TypeScript + Vite, TanStack Query for polling and caching, Recharts for charts.
Four pages: job list, new benchmark, models, and the report - which shows the recommendation
with its reasoning, the comparison table, latency and throughput-vs-batch-size charts, a GPU
telemetry timeline, and the what-if constraints form.

TypeScript matters here specifically because the API contract is large and changes; the
compiler catches a renamed field at build time rather than as a blank chart.

---

## 9. Technology choices and rejected alternatives

| Layer | Chosen | Why | Rejected alternative |
|---|---|---|---|
| Baseline runtime | PyTorch eager | What models are trained in; the "do nothing" reference everyone understands | — |
| Portable runtime | ONNX Runtime | Vendor-neutral, pluggable execution providers | — |
| NVIDIA runtime | TensorRT | Usually fastest on NVIDIA: fusion, autotuning, FP16/INT8 | Torch-TensorRT (later, as an extra adapter) |
| GPU telemetry | NVML via `nvidia-ml-py` | The same library `nvidia-smi` uses; cheap to sample in-process | Parsing `nvidia-smi` text (slow, fragile); DCGM (datacenter-oriented) |
| API | FastAPI + Pydantic | Same language as the ML code; validation; free OpenAPI docs | Express (a second language for no gain); Django (heavyweight for an API) |
| Database | PostgreSQL + SQLAlchemy | Relational data, aggregations across runs, JSON columns, and `SKIP LOCKED` gives a transactional queue | MongoDB: cross-run joins and aggregations are clumsy and there is no transactional queue primitive |
| Queue | The jobs table itself | One fewer service; job state and results in one transaction | Celery/Redis/Kafka - unjustified at under one job per second |
| Local DB | SQLite, same ORM | Tests and laptop runs need zero infrastructure | — |
| Frontend | React + TS + Vite + Recharts | Known stack; types catch API drift; fast dev server | Streamlit: quick, but reads as "notebook", not "platform" |
| CLI | Typer + Rich | Benchmark without the web stack at all | — |
| Packaging | `uv` + extras (`cpu` / `gpu` mutually exclusive) | One CUDA major across torch/ORT/TensorRT; lockfile for reproducibility | conda (slow, heavy) |
| Isolation | `multiprocessing` spawn | Clean memory baselines and crash isolation | Threads (shared CUDA context - defeats the purpose); containers per run (far too slow) |
| CI | GitHub Actions, CPU only | Free runners have no GPU; the CPU execution provider keeps the real code paths exercised | — |

---

## 10. Results and findings

Measured on a **Tesla T4** (driver 580.178.04, PyTorch 2.11+cu130, ONNX Runtime 1.32,
TensorRT 11.5, fingerprint `8c523dc422b369c4`), ResNet-18, batch size 1. See
[STATUS.md](STATUS.md) for the full table and the current state of the larger sweep.

### 10.1 What the numbers said

1. **ONNX Runtime FP16 reached 2.43× the throughput of PyTorch FP32** (816 vs 336 items/s)
   with p99 latency 2.6× lower and **identical top-1 predictions** (cosine 1.00000).
2. **PyTorch FP16 was no faster than PyTorch FP32** (323 vs 336 items/s) while ORT FP16
   more than doubled. The explanation is the interesting part: at batch 1, eager PyTorch is
   not limited by arithmetic - it is bound by kernel launch overhead and memory traffic -
   so halving the precision buys nothing. Graph fusion is what converts FP16 into real
   speed.
3. **TensorRT FP32 was 2.3× faster than ONNX Runtime FP32** - pure graph compilation, with
   no precision change at all.
4. **Every run throttled**: SM clocks fell 40–60% mid-run on the shared cloud GPU. The
   harness flagged this instead of averaging it away, and results still reproduced within
   ~2% across three independent sessions.

Finding 2 is the most useful of the four: it is a result you would not get from reading
documentation, and it is the clearest demonstration that the tool measures rather than
assumes.

### 10.2 Bugs the tooling caught

Each of these is a safeguard doing its job:

- **Fidelity ≈ 0 between PyTorch and ONNX Runtime.** Cause: untrained models got
  *different random weights* in the export process and the run process. Fix: seed weight
  initialisation so every process builds identical weights. Without the fidelity check this
  would have been published as a correct benchmark of two different networks.
- **TensorRT could not parse the graph** ("failed to import initializer fc.bias"). Cause:
  the exporter wrote a 94 KB graph plus a separate 45 MB weights file, and TensorRT was
  handed bytes with no directory to resolve them from. Fix: fold the weights inline and
  parse from the file path. This also exposed a latent cache bug - the engine cache keyed
  on a hash that described only the architecture, not the weights.
- **TensorRT 11 removed `BuilderFlag.FP16`.** Fix: build strongly typed networks from the
  FP16 graph - which is also a fairer comparison (§5.4).
- **The ONNX exporter behaved differently on Windows and Linux**, because its progress
  output contains emoji that a cp1252 console cannot encode, so it silently fell back to a
  different exporter. Same code, different graph, incomparable numbers.

---

## 11. Limitations

Stated plainly, because every one of them bounds how far the results can be trusted.

1. **Measured on shared cloud hardware.** Cloud GPUs throttle and have neighbours. Inferno
   detects and flags this, but it cannot prevent it. Dedicated hardware would give tighter
   numbers.
2. **One GPU generation.** All results are from a T4 (Turing). Conclusions may differ on
   Ampere, Ada or Hopper - FP8 does not exist on Turing at all.
3. **Synthetic input data.** Random normal tensors stand in for real images. Fine for these
   CNNs and transformers, where timing is data-independent, but **wrong for models with
   data-dependent operators** - a detector's NMS does more work when more objects are
   detected.
4. **Fidelity, not accuracy.** Agreement with the FP32 reference is not the same as task
   accuracy on a labelled dataset. For INT8 that distinction matters, which is why INT8
   depends on building a proper evaluation set.
5. **Single-input, image-shaped models.** No multi-input graphs, no LLMs, no dynamic
   sequence lengths.
6. **No serving-level measurement yet.** Everything is in-process. Real deployments add a
   server, dynamic batching and concurrent clients - and throughput at a p99 SLO under load
   is a different number from throughput measured alone.
7. **INT8 is not implemented**, only designed for.
8. **Not deployed.** A deliberate choice (§12), not an oversight.
9. **Single worker in practice.** The queue supports many; it has only ever been run with
   one at a time.

---

## 12. Future scope

In the order I would actually do them:

1. **INT8 post-training quantisation** with a calibration set, measured against real top-1
   accuracy on a labelled subset. The highest-value addition, because INT8 is where speed
   genuinely starts trading against correctness.
2. **Serving benchmark with Triton Inference Server**: dynamic batching on/off, a
   concurrency sweep, and the metric that actually matters operationally - *throughput at a
   p99 SLO under concurrent load*.
3. **More engine adapters**, each roughly one file given the interface: `torch.compile`,
   ONNX Runtime's TensorRT execution provider, CUDA Graphs (which would directly attack the
   launch-bound behaviour found in finding 2).
4. **Cross-hardware comparison** - the same sweep on T4, L4 and A10G, turning the cost
   model into a genuine "which GPU should we rent?" answer.
5. **Regression detection**: compare a new sweep against history for the same fingerprint
   and flag "12% slower than last week".
6. **Predicting instead of measuring.** With enough measurements, fit a model of latency
   over (architecture, batch size, precision, GPU) and search the configuration space with
   Bayesian optimisation rather than running every cell.
7. **LLM track**: vLLM, with its own metrics - time to first token, inter-token latency,
   KV-cache pressure, continuous batching.
8. **Deployment**, last. If a live link is ever wanted, a *static* dashboard with results
   baked in costs an hour and needs no upkeep; a full deployment on a free tier cannot
   demonstrate the interesting part anyway, because no free tier has a GPU.

---

## 13. Design FAQ

### Measurement methodology

**Q: Why do you synchronise before stopping the timer?**
GPU calls are asynchronous - launching a kernel returns immediately and the GPU executes it
later. Without a synchronise you measure the time to *submit* work, not to do it, which
gives absurd numbers like a 0.1 ms ResNet-50. I synchronise after every iteration in the
latency phase, and once at the end of the throughput phase.

**Q: Why warmup?**
The first iterations include CUDA context creation, lazy kernel loading, cuDNN's
convolution algorithm search, allocator growth and the GPU ramping up from idle clocks. I
warm up for at least 50 iterations or 2 seconds, whichever is longer.

**Q: Why p99 rather than the mean?**
Latency is right-skewed and users experience the slow requests. One stall in a hundred
barely moves the mean but is exactly what breaks an SLO. I have a test for this: 95
iterations at 10 ms and 5 at 500 ms give a mean under 40 ms while p99 exceeds 400 ms.

**Q: How do you know a run is trustworthy?**
I compute the coefficient of variation and flag anything above 5%, and I sample clocks and
throttle reasons throughout - a run whose SM clock falls more than 15% is marked as
throttled. On the shared cloud GPU every run throttled, and I report that rather than
hiding it.

**Q: How did you make the comparison fair across runtimes?**
Identical seeded input staged on the device before timing starts; TF32 set explicitly in
all three rather than inherited; I/O binding in ONNX Runtime so no engine is charged for
host copies another avoids; the same FP16 graph given to both ORT and TensorRT; and each
run in its own process so memory numbers are not contaminated.

**Q: Why run each benchmark in a separate process?**
Every runtime holds GPU memory after use - PyTorch's caching allocator, ORT's arena,
TensorRT's engine and scratch space. In one process the second engine's peak memory
includes the first's leftovers, so results depend on execution order. A fresh process gives
a clean CUDA context and memory baseline. It also isolates crashes: a build that exhausts
VRAM costs one row, not the sweep. I use `spawn` rather than `fork` because CUDA state does
not survive `fork`.

**Q: What does "GPU utilisation 95%" actually tell you?**
Only that a kernel was resident 95% of the time. It is not occupancy and not efficiency - a
tiny kernel looping forever reads 100%. I treat it as "was the GPU idle?" and nothing more.

### Runtimes and optimisation

**Q: Why is TensorRT faster than PyTorch?**
Two main reasons. It fuses layers - Conv+BN+ReLU becomes one kernel, so intermediates never
go to VRAM and back - and it autotunes, timing several candidate kernels per layer on your
actual GPU and keeping the fastest. PyTorch eager dispatches each operator separately. The
cost is a build taking minutes, which I report separately because it is a real deployment
cost.

**Q: Why can't you ship a TensorRT engine built on your laptop to a server?**
The engine is compiled for a specific GPU architecture and TensorRT version - the autotuned
kernel choices are hardware-specific. My cache key includes the ONNX hash, precision, shape
profile, TensorRT version and GPU name for exactly that reason.

**Q: Your FP32 baseline - are you sure it is FP32?**
Yes, and that is a deliberate detail. PyTorch and TensorRT default to TF32 on Ampere and
newer, which is faster than true FP32, so an uncontrolled baseline understates every
speedup. I set the flag explicitly in all three runtimes and expose TF32 as its own
precision option.

**Q: You found PyTorch FP16 was no faster than FP32. Why?**
At batch 1 the model is not arithmetic-bound - it is bound by kernel launch overhead and
memory traffic - so halving precision does not help. ONNX Runtime's FP16 doubled throughput
because its graph fusion reduces the number of kernels and the memory traffic between them.
My harness detects this class of problem directly by comparing single-request latency with
per-iteration time when requests are pipelined.

**Q: Why does throughput plateau as batch size grows?**
Larger batches raise arithmetic intensity - more compute per byte moved - so throughput
climbs while the model is memory- or launch-bound. It plateaus once compute saturates, and
it collapses if VRAM runs out. The knee is what the batch sweep is for.

**Q: What is ONNX, and why use it?**
A graph format - operators, weights, typed I/O, versioned by opset - that decouples the
training framework from the serving runtime. Export once, run on ONNX Runtime, TensorRT,
OpenVINO or mobile. In Inferno it is also the common input that makes the runtime
comparison apples-to-apples.

**Q: How do you know an optimisation did not break the model?**
Every run is compared against FP32 reference outputs computed from the same seeded input:
cosine similarity, max absolute error and top-1 agreement. The recommender can reject a
configuration for being wrong rather than slow. This caught a real bug where two processes
had built the same architecture with different random weights.

### Systems design

**Q: Why separate the API from the worker?**
Benchmarks take minutes, so a synchronous request would hang; GPU work crashes, which must
not take down the web service; and the API should be deployable without a GPU. The worker
pulls over outbound HTTPS, so the GPU machine needs no inbound connectivity - the same
model as self-hosted CI runners. It paid off literally: when my laptop GPU failed, I moved
measurement to a cloud GPU with no code changes.

**Q: Why use PostgreSQL as a queue instead of Redis or Celery?**
Throughput here is under one job per second - a GPU runs one benchmark at a time - so the
queue's job is correctness under crashes, not scale. `SELECT ... FOR UPDATE SKIP LOCKED`
gives atomic claiming in one table, with job state and results in the same transaction, and
no extra service to operate. I would move to a broker when there are many workers of
different types, or other consumers needing fan-out.

**Q: What happens if a worker dies mid-job?**
It holds a lease it must renew every 30 seconds. If it stops, the lease expires, the next
worker to claim picks the job up and any run left `running` is reset to `pending`. Result
submission is idempotent (`PUT`), so a retry after a network failure overwrites rather than
duplicating.

**Q: Why expand the matrix at submit time rather than on the worker?**
Progress is meaningful immediately ("7 of 24"), skipped combinations are explained up front
with reasons, and the plan survives a worker dying.

**Q: Why not accept `.pt` uploads?**
`torch.load` unpickles, and unpickling executes arbitrary code - accepting user checkpoints
would be remote code execution as a feature. I accept ONNX, which is a data-only graph
format, and validate it on upload.

**Q: Why store per-iteration samples in a separate table?**
They are large and rarely queried. One row per run holding arrays, rather than one row per
sample, keeps a 24-run sweep from writing ~100,000 rows and keeps the `runs` table small
enough to stay cached for list and chart queries.

### The recommender

**Q: How do you decide what "best" means?**
I do not - the user does, through constraints and an objective. I filter to the feasible
set, compute the Pareto frontier over (minimise p99, maximise throughput, minimise memory),
then rank the frontier by their chosen objective. Everything dominated is discarded
automatically, because another configuration beats it on every axis.

**Q: Why rule-based rather than a learned model?**
Auditability. An infrastructure recommendation you cannot interrogate will not be trusted
or acted on. Every answer carries its numbers, the baseline comparison and the rejected
alternatives with reasons. Prediction is future work for *reducing how much you must
measure*, not for replacing the explanation.

**Q: Why an O(n²) Pareto algorithm?**
n is the size of a sweep - tens of configurations. The naive dominance test is obviously
correct and runs instantly; the asymptotically better sweep-line approach only pays off in
two dimensions at much larger n. I would revisit it if sweeps grew to thousands.

### Project-level

**Q: What was the hardest bug?**
TensorRT failing to parse the ONNX with "failed to import initializer fc.bias". The message
blames a tensor, but the real cause was that the exporter had written weights to a separate
sidecar file and TensorRT was being handed raw bytes with no directory to resolve them
from. I found it by dumping the ONNX initializers and seeing `data_location: EXTERNAL`. The
fix made exports self-contained, which also fixed a latent cache bug - the engine cache was
keyed on a hash describing only the architecture, not the weights.

**Q: What would you do differently?**
I would build the fidelity check before the timing code. I wrote timing first, and the
first cross-engine comparison I ran was silently comparing two different sets of random
weights. The check caught it, but earlier it would have saved a debugging session - and in
a benchmark tool, correctness checks are not a nice-to-have, they are what makes the
numbers worth anything.

**Q: How would you extend it to LLMs?**
Different metrics, so a new harness rather than a new engine: time to first token,
inter-token latency, and tokens per second under continuous batching. The dominant
constraint becomes KV-cache memory rather than weights, and the serving layer (vLLM with
PagedAttention) matters more than the kernel layer.

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **CUDA** | NVIDIA's GPU programming platform |
| **Kernel** | A function executed on the GPU across many threads |
| **Stream** | An ordered queue of GPU work; separate streams can overlap |
| **Synchronise** | Block the CPU until queued GPU work has completed |
| **SM** | Streaming Multiprocessor - a GPU's core cluster |
| **Tensor Core** | Dedicated matrix-multiply unit for FP16/BF16/TF32/INT8 |
| **TF32** | 19-bit format with FP32 range and 10-bit mantissa; default for convolutions on Ampere+ |
| **FP16 / INT8** | Half-precision float / 8-bit integer; faster, less precise |
| **Quantisation** | Converting weights and activations to a lower-precision format |
| **Calibration** | Measuring activation ranges on sample data to choose INT8 scales |
| **NVML** | NVIDIA Management Library - the telemetry API behind `nvidia-smi` |
| **ONNX** | Open Neural Network Exchange - a portable model graph format |
| **Opset** | The versioned set of operator definitions an ONNX file targets |
| **Execution Provider** | An ONNX Runtime hardware backend (CPU, CUDA, TensorRT, …) |
| **I/O binding** | Keeping ORT inputs and outputs on the device to avoid per-call copies |
| **TensorRT engine / plan** | A model compiled for one GPU architecture and TensorRT version |
| **Optimization profile** | The min/opt/max shape range a TensorRT engine supports |
| **Strongly typed network** | A TensorRT network whose precision comes from the graph, not builder flags |
| **Layer fusion** | Merging several layers into one kernel to avoid memory round-trips |
| **Latency p99** | The value 99% of requests come in under |
| **Throughput** | Items processed per second |
| **Coefficient of variation** | Standard deviation ÷ mean; a noise indicator |
| **Pareto frontier** | The set of configurations not beaten on every objective by another |
| **Cosine similarity** | Directional agreement between two output tensors |
| **Top-1 agreement** | Fraction of inputs where the predicted class is unchanged |
| **SKIP LOCKED** | PostgreSQL clause letting a reader skip rows locked by others |
| **Lease** | A deadline by which a worker must check in, or its job is reassigned |
| **Idempotent** | An operation that can be repeated safely with the same result |
| **MLPerf** | The industry-standard ML benchmark suite; source of the SingleStream / Offline scenario split |
