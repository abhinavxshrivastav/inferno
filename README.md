# Inferno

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

## Results

> Nothing here yet. This section is filled in from real runs on real hardware - see
> `results/` for the raw JSON. Numbers copied from a blog post are worse than no numbers.

| model | GPU | best config | vs PyTorch FP32 | fidelity |
|---|---|---|---|---|
| _pending_ | | | | |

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

## Status

v0.1 - measurement core, three engines, recommender, API, worker and dashboard.
INT8, Triton serving benchmarks and deployment are on the roadmap.

## License

MIT
