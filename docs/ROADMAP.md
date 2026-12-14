# Roadmap

v0.1 (this repository) is the measurement core, three engines, the recommender, the API,
the worker and the dashboard - verified end to end on CPU. Everything below turns it into
a project with real GPU results behind it.

## Milestones

| # | Milestone | Done when | Week |
|---|---|---|---|
| M0 | Environment ready | `inferno env` shows the RTX 4060, CUDA ✓, ORT CUDA EP ✓, TensorRT ✓ | 1 |
| M1 | First honest benchmark | ResNet-50 PyTorch GPU latency distribution, and you can explain why sync and warmup matter | 1 |
| M2 | Three-engine comparison | PyTorch vs ORT vs TensorRT at FP32/FP16, fidelity above threshold | 3 |
| M3 | Methodology hardened | throughput-vs-batch curves, noise/throttle flags, harness within ~10% of `trtexec` | 4 |
| M4 | INT8 | PTQ engine + top-1 accuracy on a labelled subset | 5 |
| M5 | **v0.5 - real results published** | README with measured charts and findings for ≥3 models | 6 |
| M6 | Recommender v2 | what-if constraints, Pareto chart, cost and energy per inference | 7 |
| M7 | Serving benchmark | Triton with dynamic batching, concurrency sweep, throughput at a p99 SLO | 9 |
| M8 | **v1.0 - deployed + write-up** | public dashboard, laptop worker, blog post, demo video | 12 |

## Week by week (~12 h/week)

Each week: **learn → read the code → write the exercise → ship something**. Keep a
`docs/journal.md`; the notes become interview answers.

| Week | Focus | Read | Exercise (you write it) | Ships |
|---|---|---|---|---|
| 1 | Setup + GPU fundamentals | [SETUP.md](SETUP.md), [LEARNING.md](LEARNING.md) §1–2, `core/harness.py` | Delete `engine.sync()` and watch latency "improve" 10×; set `warmup_iters=0` and inspect the first 20 samples | M0, M1 |
| 2 | ONNX + ONNX Runtime | LEARNING §3, `models/export.py`, `engines/onnxruntime_engine.py` | Open the graph in Netron; compare CPU EP vs CUDA EP; disable I/O binding and measure the copy cost; add `graph_optimization_level` as a sweep dimension | ORT results |
| 3 | TensorRT | LEARNING §4, `engines/tensorrt_engine.py` | Build with `trtexec` and compare against Inferno; add a persistent timing cache; measure per-batch engines vs one shared profile | M2 |
| 4 | Methodology hardening | METHODOLOGY.md | One Nsight Systems trace; add the end-to-end latency mode (with H2D/D2H); add cooldowns between runs; write up the evidence | M3 |
| 5 | INT8 | LEARNING §5 | Calibration set (Imagenette or an ImageNet-val subset), Q/DQ → TensorRT, top-1 accuracy evaluation, `Precision.INT8` end to end | M4 |
| 6 | **v0.5 release** (buffer week) | - | Full sweeps on ResNet-50, MobileNetV3 and ViT-B/16; README charts and findings; tag v0.5 | M5 |
| 7 | Recommender v2 | `recommend/` | Cost per 1M and energy per inference in the UI; a Pareto scatter; persist what-if queries | M6 |
| 8 | More engines | `engines/base.py` | `torch.compile`, the ORT TensorRT EP, CUDA Graphs - each is one new engine adapter | new findings |
| 9 | Serving benchmark | LEARNING §6 | Triton in Docker with your TRT engine; dynamic batching on/off; concurrency sweep → latency/throughput curve | M7 |
| 10 | Dashboard v2 | `frontend/` | History across jobs, compare two jobs, regression detection ("12% slower than last week"), server-sent events for live progress | UI v2 |
| 11 | Deploy | DESIGN.md | GPU worker container; control plane on a free tier; optional cloud-GPU cross-hardware run; CI polish | live demo |
| 12 | The story | - | Blog post, 2-minute video, resume bullets with *your* measured numbers, drill LEARNING §7 | M8 |

**If you slip**, cut from weeks 8–10. Never cut week 4 (methodology) or week 12 (the story):
one is why the numbers are trustworthy, the other is why anyone hears about them.

## Backlog (after v1)

- Torch-TensorRT and OpenVINO adapters
- FP8 on Ada
- An LLM track: vLLM, TTFT / inter-token latency, KV-cache pressure - a small model fits in 8 GB
- Predicting latency for unseen configurations instead of measuring every cell (Bayesian
  optimisation over the matrix)
- Multi-worker scheduling and cross-GPU comparison as a first-class feature
- Kubernetes deployment with the NVIDIA GPU Operator
