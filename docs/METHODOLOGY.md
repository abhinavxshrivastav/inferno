# Methodology: how every number is measured

A benchmark tool that reports wrong numbers is worse than no tool, because people act on
it. This document is the contract: what Inferno measures, how, and - just as important -
what each number does **not** mean.

Everything here is implemented in
[`core/harness.py`](../src/inferno/core/harness.py) and
[`core/runner.py`](../src/inferno/core/runner.py); the tests in `tests/` are written
against these claims.

---

## 1. One run = one fresh process

Every cell of the matrix (engine × precision × batch size) is executed in its own spawned
subprocess, and nothing else runs on the GPU at the time.

**Why.** Every runtime holds on to device memory after you are done with it: PyTorch's
caching allocator keeps freed blocks for reuse, ONNX Runtime keeps an arena per session,
TensorRT holds the engine plus its scratch space. Measure two runtimes in one process and
the second one's "peak memory" includes whatever the first refused to give back - so the
result depends on the order you ran them in, which is not a property of the model.

A fresh process also means a fresh CUDA context and a clean memory baseline, and it
contains crashes: an out-of-memory TensorRT build costs one failed row instead of the
whole sweep. `spawn`, not `fork` - CUDA state does not survive a fork.

## 2. Identical inputs, staged on the device

The input batch is generated from a seed derived from `(seed, batch_size)`, so every
engine at a given batch size sees **the same bytes**. It is copied to the device once,
before timing starts.

**What this excludes:** host-to-device and device-to-host copies, and any preprocessing.
The reported latency is therefore *compute latency*, comparable across runtimes. A
production request also pays for transfers; measuring that end-to-end variant is a
deliberate second mode (see "Not measured yet" below), not a silent default.

**Caveat.** Random normal data stands in for normalised images. Timing does not depend on
the values for the models in the zoo - but it does for data-dependent operators (the NMS
step in a detector, early-exit branches), so those should be benchmarked with real frames.

## 3. Warmup

Warmup runs until *both* a minimum iteration count and a minimum wall-clock duration have
passed (default 50 iterations / 2 seconds), and its timings are discarded.

**Why.** The first iterations are not the steady state. They pay for CUDA context
creation, lazy kernel module loading, cuDNN's algorithm search (`cudnn.benchmark` tries
several convolution algorithms and keeps the fastest), memory pool growth, and the GPU
clocking up from idle. Including them inflates the mean and destroys the tail.

## 4. Latency phase - synchronise every iteration

```python
t0 = time.perf_counter_ns()
engine.infer()
engine.sync()          # <- without this you are timing a Python call, not a forward pass
samples.append((time.perf_counter_ns() - t0) / 1e6)
```

**Why the sync.** CUDA calls are asynchronous: `infer()` only *enqueues* work on a stream
and returns immediately. Without an explicit device synchronise you measure kernel launch
overhead - microseconds - and conclude that ResNet-50 runs in 0.2 ms. This is the single
most common benchmarking bug, and it is why the harness owns the timing loop rather than
leaving it to each engine.

This is the "one request at a time" number a latency SLO is written against; MLPerf calls
the equivalent scenario *SingleStream*.

**Reported:** p50, p90, p95, p99, mean, std, min, max, and the coefficient of variation,
over `iters × repeats` samples (default 300 × 3).

**Why percentiles, not the mean.** Latency is right-skewed. One stalled iteration barely
moves the mean but is exactly what a user behind a p99 SLO experiences. Note that a tail
statistic needs samples to have a tail: p99 over 100 samples is interpolated between the
99th and 100th value and is not trustworthy, which is why the default is 900.

## 5. Throughput phase - one synchronise at the end

```python
t0 = time.perf_counter()
for _ in range(K):
    engine.infer()     # enqueue K iterations back to back
engine.sync()          # one sync for the whole burst
items_per_second = K * batch_size / (time.perf_counter() - t0)
```

**Why separately.** Synchronising after every iteration leaves the GPU idle while Python
prepares the next launch. A real batch server never does that - it keeps the queue full.
Measuring throughput with per-iteration syncs understates it, sometimes badly, for small
models. MLPerf calls the equivalent scenario *Offline*.

**Derived signal.** `launch_overhead_ratio = latency_p50 / (burst_time / K)`. Much above
1 means the GPU was starved between launches in the latency phase: the model is small
enough that launch and synchronisation overhead dominates, and CUDA Graphs or a bigger
batch would help more than a faster kernel.

## 6. Precision is controlled, not inherited

| Precision | What Inferno does |
|---|---|
| `fp32` | **Strict FP32.** TF32 is explicitly *disabled*: `torch.backends.cudnn.allow_tf32=False` and `matmul.allow_tf32=False`, `config.clear_flag(BuilderFlag.TF32)` in TensorRT, `use_tf32: 0` on the ORT CUDA EP. |
| `tf32` | The same graph with TF32 *enabled* - i.e. what "FP32" silently means by default on Ampere and newer. |
| `fp16` | PyTorch: `model.half()`. ONNX Runtime: the graph converted with `keep_io_types=True`, so inputs and outputs stay FP32 and only internal compute is halved. TensorRT: the FP16 builder flag, leaving the builder free to keep individual layers in FP32 where that is faster or needed. |

**Why this matters.** PyTorch's cuDNN path and TensorRT both enable TF32 by default. An
uncontrolled "FP32 baseline" is therefore already accelerated, and every speedup you
report against it is understated - while a competitor who disabled it reports bigger
numbers for the same hardware. Making TF32 an explicit, separately measurable mode is the
only way the comparison is meaningful.

## 7. Memory

Reported as **peak device memory minus the pre-CUDA baseline**, sampled from NVML inside
the isolated process.

- It *includes* the CUDA context (a few hundred MB). That is honest: a deployment pays for
  it too.
- It is comparable across runtimes, unlike each framework's own allocator counter
  (`torch.cuda.max_memory_allocated` only sees PyTorch's allocations). The
  framework-reported figure is stored separately, as `gpu_mem_framework_mb`, and is only
  comparable within one runtime.
- Under **WSL2, NVML cannot report per-process memory at all**, which is precisely why
  the measurement is a device-level delta on an otherwise idle GPU. If the device is not
  idle when a run starts, the run is flagged.

## 8. Fidelity - did the optimisation change the answer?

Before any run, a reference pass produces FP32 outputs for the same seeded input at each
batch size. Every run then reports:

- **cosine similarity** to the reference output,
- **max absolute error**,
- **top-1 agreement** (for classifiers: how often `argmax` still picks the same class).

**Why fidelity rather than accuracy.** Task accuracy needs a labelled dataset per model;
fidelity to FP32 needs nothing and works for any model, which makes it a usable *gate*:
the recommender rejects a configuration whose cosine similarity falls below the
constraint, no matter how fast it is. Real task accuracy (top-1 on a labelled subset,
mAP for detectors) is the right metric once INT8 quantisation lands - an INT8 model can
hold cosine similarity and still lose accuracy on the classes that matter.

This check has already earned its place: it caught untrained models being materialised
with *different* random weights in the export process than in the run process - a bug
that would have quietly poisoned every fidelity number in the project.

## 9. Telemetry and noise flags

An NVML sampler thread records utilisation, device memory, SM clock, temperature, power
and the driver's throttle reasons about every 20 ms throughout the measured phases.

A run is flagged when:

| Flag | Trigger | What it means |
|---|---|---|
| noisy | latency CV > 5% | thermal drift, background load, or too few iterations - treat the run as a draft |
| throttling | driver reports a power/thermal reason, or the SM clock falls > 15% during the run | the GPU slowed itself down; the comparison is no longer apples-to-apples |
| GPU not idle | > 512 MB already in use before the run started | the memory delta includes another process |
| launch-bound | `launch_overhead_ratio` > 1.5 | the GPU was waiting on the CPU between launches |

**Reading "GPU utilisation" correctly.** NVML reports the fraction of *time* in the
sampling window during which at least one kernel was resident. It is not occupancy and
not "how much of the GPU you are using": one tiny kernel looping forever also reads 100%.
Treat it as "was the GPU idle?" and use Nsight Systems when the question is "was it
efficient?".

## 10. Reproducibility

Every run stores an environment fingerprint - GPU, driver, CUDA, cuDNN, torch, ONNX
Runtime and TensorRT versions, OS, and whether it was WSL2 - hashed into a single id.
Results are only comparable within one fingerprint. A 12% regression after a driver
update is a finding; a 12% difference between two machines is not.

Runs within a sweep are **interleaved** (a deterministic shuffle) rather than grouped by
engine, so that a GPU heating up over a long sweep does not systematically penalise
whichever engine happened to be scheduled last.

## 11. What is deliberately not measured yet

| Not measured | Why, and when it arrives |
|---|---|
| End-to-end latency including H2D/D2H copies | A separate, labelled mode - mixing it into the compute number would make runtimes with different I/O paths incomparable (week 4). |
| Task accuracy on a labelled dataset | Needed for INT8, where fidelity alone can hide a real accuracy loss (week 5). |
| Throughput under concurrent load at a latency SLO | That is a *serving* question, not a runtime question: it needs a server with dynamic batching (Triton, week 9). |
| Kernel-level analysis (occupancy, memory throughput) | Nsight Compute territory; out of scope for a comparison harness. |
| Multi-GPU, MIG, MPS | Single-GPU only by design. |

## 12. Known limitations of this setup

- **Laptop GPU.** An RTX 4060 Laptop's power limit varies by chassis and thermal state.
  Absolute numbers are specific to this machine; ratios between runtimes are the portable
  finding.
- **WSL2** adds a little kernel-launch overhead versus bare-metal Linux and blocks
  per-process NVML memory.
- **TensorRT engine builds are non-deterministic at the margin**: tactic selection times
  candidate kernels, so two builds of the same graph can differ by a few percent.
- **Batch-1 numbers on small models are dominated by launch overhead**, which is a real
  property of the deployment, but means they say more about the CPU and the driver than
  about the GPU.
