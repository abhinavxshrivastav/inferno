# Inferno

[![CI](https://github.com/abhinavxshrivastav/inferno/actions/workflows/ci.yml/badge.svg)](https://github.com/abhinavxshrivastav/inferno/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)

**A model is trained once and served millions of times. Inferno measures what that costs.**

Inferno benchmarks the same model across PyTorch, ONNX Runtime and TensorRT, sweeps
precisions and batch sizes, profiles the GPU while it does it, and then recommends the
configuration that best meets *your* latency, memory and accuracy constraints - with the
numbers and the rejected alternatives shown alongside.

```
                  latency p50/p99 · throughput · GPU memory · utilisation
                  clocks · power · output fidelity vs FP32
   model  ──▶  [ PyTorch | ONNX Runtime | TensorRT ] × [ fp32 | fp16 ] × [ 1 | 8 | 16 | 32 ]
                                      │
                                      ▼
              constraints ──▶ feasible set ──▶ Pareto frontier ──▶ recommendation
```

## Why this exists

Teams pick a serving stack by guesswork, and the cost of guessing wrong is paid on every
single request. The hard part is not running a model - it is measuring it *honestly*:

- GPU calls are asynchronous, so timing without a device synchronise measures a Python
  function call, not a forward pass;
- the first iterations pay for CUDA init, cuDNN autotuning and clock ramp-up;
- "FP32" in PyTorch and TensorRT is TF32 by default on modern GPUs, which quietly
  understates every speedup measured against it;
- each runtime keeps its own memory pool, so measuring two of them in one process makes
  the second look worse than it is;
- `nvidia-smi`'s "GPU utilisation" is the fraction of *time* a kernel was resident, not
  how much of the GPU was doing useful work.

Inferno's measurement protocol is written down in [docs/METHODOLOGY.md](docs/METHODOLOGY.md)
and every number it stores carries the environment fingerprint that produced it.

## Results

Measured on an **NVIDIA Tesla T4** (driver 580.178.04, PyTorch 2.11.0+cu130, ONNX Runtime
1.32.0 with the CUDA execution provider, TensorRT 11.5.0.63) - ResNet-18, batch size 1,
50 iterations after 20 warmup. Fidelity is cosine similarity against the FP32 reference.

| engine | precision | p50 ms | p99 ms | items/s | GPU MB | fidelity |
|---|---|---|---|---|---|---|
| ONNX Runtime | fp16 | **1.24** | **1.28** | **816** | 192 | 1.00000 |
| TensorRT | fp32 | 1.31 | 1.34 | 780 | 194 | 1.00000 |
| ONNX Runtime | fp32 | 2.98 | 3.04 | 337 | 190 | 1.00000 |
| PyTorch | fp32 | 2.97 | 3.35 | 336 | 234 | 1.00000 |
| PyTorch | fp16 | 2.97 | 3.63 | 323 | 188 | 1.00000 |

**Three things worth noticing:**

1. **2.43× throughput for free.** ONNX Runtime FP16 against the PyTorch FP32 baseline, with
   p99 latency 2.6× lower and *identical* top-1 predictions.
2. **FP16 alone does nothing in eager PyTorch** (323 vs 336 items/s) while ONNX Runtime FP16
   more than doubles. At batch 1 the model is bound by kernel launch overhead and memory
   traffic, not arithmetic - so halving precision only pays once graph fusion has removed
   the overhead around it. This is the kind of result you cannot get from documentation.
3. **TensorRT FP32 beat ONNX Runtime FP32 by 2.3×** at unchanged precision - pure graph
   compilation, no accuracy trade at all.

Every run on this shared cloud GPU throttled (SM clocks fell 40-60% mid-run). The harness
flagged it rather than averaging it away, and the figures still reproduced within ~2% across
three independent sessions.

> **Scope of these numbers:** one model at one batch size. The full sweep (ResNet-50,
> MobileNetV3, ViT-B/16 across batch sizes 1/8/16/32, plus TensorRT FP16) is in progress;
> raw JSON for every run is committed under [`results/`](results/) as it lands.

### The report it produces

![Benchmark report: the recommendation with its reasoning, the rejected alternatives, and a what-if constraints form](docs/images/dashboard-report.jpg)

Every recommendation shows its working: which configurations were feasible, which are on
the Pareto frontier, how the winner compares to the PyTorch FP32 baseline, whether the
outputs still match, and any reason to distrust the run. Changing the constraints re-ranks
instantly, with no GPU work - the measurements are already on disk.

![Results table and charts: per-configuration latency, and throughput against batch size](docs/images/dashboard-charts.jpg)

*Screenshots show a CPU sweep, so the GPU memory, clock and power panels are empty - the
dashboard states that rather than drawing a chart of nothing.*

## Quick start

```bash
uv sync --extra gpu --extra api --extra dev     # or --extra cpu on a machine without NVIDIA
uv run inferno env                              # what can this machine actually run?
uv run inferno bench resnet50 --engines pytorch,onnxruntime,tensorrt \
                              --precisions fp32,fp16 --batch-sizes 1,8,16,32
```

Then the platform, if you want history and a dashboard:

```bash
docker compose up -d db          # Postgres (optional - SQLite works out of the box)
uv run inferno api               # control plane at http://127.0.0.1:8000/docs
uv run inferno worker            # GPU worker: pulls jobs, runs them, posts results
cd frontend && npm install && npm run dev
```

No NVIDIA GPU to hand? [`docs/CLOUD_GPU.md`](docs/CLOUD_GPU.md) runs the same sweep on a
free cloud GPU, and `inferno import` loads the results back into the dashboard.

## Architecture

```
React dashboard ──▶ FastAPI ──▶ PostgreSQL (jobs table doubles as the queue)
                                    ▲
                  claim / heartbeat / results, outbound HTTPS only
                                    │
                        GPU worker agent ──spawn──▶ one subprocess per run
                                                     ├─ engine adapter
                                                     ├─ timing harness
                                                     ├─ NVML sampler
                                                     └─ fidelity check
```

The control plane never touches a GPU, so it can be deployed on a free tier while the
worker runs on whatever machine has the GPU. See [docs/DESIGN.md](docs/DESIGN.md).

## Documentation

| | |
|---|---|
| [docs/EXPLAINED.md](docs/EXPLAINED.md) | **Start here** — the whole project from zero: architecture, every design choice, limitations, design FAQ |
| [docs/STATUS.md](docs/STATUS.md) | Where the project stands, measured results, decisions, what's next |
| [docs/SETUP.md](docs/SETUP.md) | Windows → WSL2 → CUDA → your first benchmark |
| [docs/CLOUD_GPU.md](docs/CLOUD_GPU.md) | No NVIDIA GPU on hand? Run the sweep on a borrowed one |
| [docs/METHODOLOGY.md](docs/METHODOLOGY.md) | How every number is measured, and what it does not mean |
| [docs/DESIGN.md](docs/DESIGN.md) | Architecture and the decisions behind it |
| [docs/LEARNING.md](docs/LEARNING.md) | GPU, ONNX and TensorRT concepts, beginner to advanced |
| [docs/ROADMAP.md](docs/ROADMAP.md) | Milestones and the week-by-week plan |

## Limitations

What these numbers do **not** tell you. Stated here because the bounds on a measurement are
part of the measurement:

- **One GPU generation.** Everything so far is a Tesla T4 (Turing). Ampere, Ada and Hopper
  behave differently, and FP8 does not exist on Turing at all.
- **Shared cloud hardware.** Clocks and neighbours are outside our control. Inferno detects
  and flags throttling but cannot prevent it; dedicated hardware would give tighter numbers.
- **Synthetic input.** Random tensors stand in for real data. Fine for these CNNs and
  transformers, where timing is data-independent - *wrong* for models with data-dependent
  operators, such as a detector whose NMS cost scales with the number of detections.
- **Fidelity, not task accuracy.** Agreement with the FP32 reference is not the same as
  accuracy on a labelled dataset. That distinction starts to matter for INT8.
- **Single-input, image-shaped models.** No multi-input graphs, no LLMs, no dynamic
  sequence lengths.
- **In-process measurement only.** No serving layer yet, so no dynamic batching and no
  concurrent clients - and throughput under load at a p99 SLO is a different number.
- **INT8 is designed for, not implemented.**

## Status

v0.1 - measurement core, three engines, recommender, API, worker and dashboard.
42 tests, CPU-only CI. INT8, Triton serving benchmarks and cross-hardware comparison are on
the [roadmap](docs/ROADMAP.md).

## License

MIT
