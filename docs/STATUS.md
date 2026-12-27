# Project status

**Last updated:** 27 December 2026

Where Inferno stands, what has been measured, and what is planned next. For the full
explanation of how the system works, see [EXPLAINED.md](EXPLAINED.md).

---

## 1. Current state

| Area | State |
|---|---|
| Measurement core (harness, telemetry, fidelity, process isolation) | Complete, tested |
| Engines: PyTorch, ONNX Runtime, TensorRT | Complete; verified on GPU except TensorRT FP16 |
| Recommender (constraints → Pareto frontier → ranked result) | Complete, tested |
| API, job queue, lease recovery, worker agent | Complete, verified running end to end |
| React dashboard | Complete, type-checked, verified against the live API |
| `inferno import` (load sweeps measured on other machines) | Complete, tested |
| Tests / lint | 42 tests passing, `ruff check` clean |
| CI (GitHub Actions) | Lint + CPU tests + frontend build |
| Published benchmark results | Partial — see §3 |
| Deployment | Out of scope — see §5 |

---

## 2. Measurement hardware

The development machine has no usable NVIDIA GPU, so GPU measurements run on a cloud
**Tesla T4** via [`scripts/kaggle_inferno.ipynb`](../scripts/kaggle_inferno.ipynb). This
needs no architectural change: the control plane never touches CUDA and the worker was
always designed to run on a separate machine. See [CLOUD_GPU.md](CLOUD_GPU.md).

Local development and the full test suite are CPU-only and fully functional.

**Measurement environment** (fingerprint `8c523dc422b369c4`): Tesla T4 15 GB, driver
580.178.04, PyTorch 2.11.0+cu130, ONNX Runtime 1.32.0 with the CUDA execution provider
active, TensorRT 11.5.0.63.

---

## 3. Results measured so far

> Every figure below was measured on the environment above. Nothing is estimated.

### ResNet-18, batch size 1, Tesla T4

Smoke-run settings (50 iterations, 1 repeat, 20 warmup) — indicative; the full sweep across
models and batch sizes is still outstanding.

| engine | precision | p50 ms | p99 ms | items/s | GPU MB | cosine vs FP32 |
|---|---|---|---|---|---|---|
| ONNX Runtime | fp16 | 1.24 | 1.28 | 816 | 192 | 1.00000 |
| TensorRT | fp32 | 1.31 | 1.34 | 780 | 194 | 1.00000 |
| ONNX Runtime | fp32 | 2.98 | 3.04 | 337 | 190 | 1.00000 |
| PyTorch | fp32 | 2.97 | 3.35 | 336 | 234 | 1.00000 |
| PyTorch | fp16 | 2.97 | 3.63 | 323 | 188 | 1.00000 |
| TensorRT | fp16 | — | — | — | — | not yet verified |

**Findings:**

1. **ONNX Runtime FP16 reached 2.43× the throughput of PyTorch FP32** (816 vs 336 items/s)
   with p99 latency 2.6× lower and identical top-1 predictions.
2. **PyTorch FP16 was no faster than PyTorch FP32** (323 vs 336 items/s) while ONNX Runtime
   FP16 more than doubled. At batch 1 eager PyTorch is bound by kernel launch overhead and
   memory traffic rather than arithmetic, so halving precision alone buys nothing; graph
   fusion is what converts FP16 into throughput.
3. **TensorRT FP32 was 2.3× faster than ONNX Runtime FP32** — graph compilation alone, at
   unchanged precision.
4. **Every run throttled.** SM clocks fell 40–60% mid-run on the shared cloud GPU. The
   harness flagged this rather than averaging it away, and results still reproduced within
   roughly 2% across three independent sessions.

CPU results (ResNet-18 on a Ryzen 7 7840HS, ONNX Runtime ≈1.6× PyTorch eager) exist only to
verify the pipeline end to end and say nothing about GPU performance.

---

## 4. Issues found and fixed

Each was caught by a safeguard in the tooling rather than by chance.

| Symptom | Root cause | Fix |
|---|---|---|
| ONNX Runtime fidelity ≈ 0 against PyTorch | Untrained models received *different random weights* in the export process and the run process | Seed weight initialisation in the loader so every process builds identical weights |
| "0 configurations on the Pareto frontier" on CPU | A candidate missing any objective axis (GPU memory is unavailable on CPU) was excluded entirely | Compute the frontier only over axes every candidate has |
| ONNX export differed between Windows and Linux | The dynamo exporter prints emoji; a cp1252 console raised `UnicodeEncodeError` and the code fell back silently to the TorchScript exporter | Capture the exporter's output so the choice of exporter is deliberate |
| Risk of ONNX Runtime running on CPU while labelled a GPU result | ORT falls back to the CPU provider with only a warning when CUDA libraries cannot be loaded | Preload the CUDA libraries, retry once, and raise if the active provider is not CUDA |
| TensorRT: "Failed to import initializer: fc.bias" | The exporter wrote a 94 KB graph plus a separate 45 MB weights file; TensorRT received bytes with no directory from which to resolve them | Fold weights inline so exports are self-contained, and parse from the file path. Also fixed a latent cache bug where the engine cache keyed on a hash describing only the architecture |
| TensorRT: `BuilderFlag has no attribute FP16` | TensorRT 11 removed weak-typed precision flags | Build FP16 as a strongly typed network from the FP16 graph, which is also a fairer comparison |

---

## 5. Design decisions

- **Scope is frozen** at the current feature set. Depth of evidence matters more here than
  breadth of features.
- **No deployment.** A hosted demo cannot exercise the interesting path, because no free
  tier provides a GPU, and an unmaintained demo link degrades over time. The architecture
  already separates the control plane from the GPU worker. If a live link becomes useful, a
  static dashboard with results baked in is an hour's work and needs no upkeep.
- **Measured numbers only.** No figure is published unless it was measured, and every
  result carries the environment fingerprint that produced it.
- **ONNX-only uploads.** `.pt` checkpoints are pickles and unpickling executes arbitrary
  code, so accepting them would be a remote code execution vector.

---

## 6. Planned next

1. Verify TensorRT FP16 on the strongly typed build path.
2. Run the full sweep: ResNet-50, MobileNetV3 and ViT-B/16 across batch sizes 1/8/16/32.
3. Import the results, publish the charts and findings in the README.

Deferred deliberately: INT8 post-training quantisation, Triton serving benchmarks,
`torch.compile` and CUDA Graphs as additional engine adapters, and cross-hardware
comparison on rented GPUs. See [ROADMAP.md](ROADMAP.md).

---

## 7. Commands

```bash
inferno env                      # what this machine can run
inferno bench resnet50 --engines pytorch,onnxruntime,tensorrt --precisions fp32,fp16 \
                       --batch-sizes 1,8,16,32
inferno import results/x.json    # load results measured on another machine
inferno api                      # control plane on :8000 (/docs for OpenAPI)
inferno worker                   # GPU worker; polls the API over HTTPS
pytest -q                        # 42 tests, no GPU required
ruff check .
```

Local development installs with `pip install -e ".[cpu,api,dev]"`. On a cloud GPU, install
with **no** extras and add `onnxruntime-gpu tensorrt nvidia-ml-py onnxscript
onnxconverter-common` separately, so the image's CUDA-matched torch is not overwritten by
the PyPI wheel.
