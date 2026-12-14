# Project status and context

**Last updated:** 14 December 2026 · **Repo:** https://github.com/abhinavxshrivastav/inferno

A working record of where Inferno stands, what was decided and why, and what happens
next. Read this first when picking the project back up.

---

## 1. What Inferno is, in one paragraph

A model is trained once and then served millions of times, so the choice of *how* to run
it - which runtime, which numeric precision, which batch size - decides its latency,
memory use and serving cost. One trained model has dozens of valid deployments that differ
severalfold in speed. Most teams pick by guesswork, because measuring GPU inference
correctly is deceptively hard. Inferno runs a model through every combination, measures it
under a defensible protocol, checks that the optimisations did not change the predictions,
and recommends the best configuration for a given set of constraints - with its reasoning
and its rejected alternatives shown.

**The project is a measurement instrument, not a model.** The hard part is producing
numbers that are true. That is what makes it unusual in a student portfolio.

---

## 2. Current state

| Area | State |
|---|---|
| Measurement core (harness, telemetry, fidelity, process isolation) | Built, tested |
| Engines: PyTorch, ONNX Runtime, TensorRT | Built; all three verified on a GPU except TensorRT FP16 |
| Recommender (constraints → Pareto → ranked + rationale) | Built, tested |
| API, job queue, lease recovery, worker agent | Built, tested, **verified running live** |
| React dashboard | Built, type-checks, **verified in a browser against the live API** |
| `inferno import` (load sweeps measured elsewhere) | Built, tested |
| Tests / lint | **42 tests passing**, `ruff check` clean |
| CI (GitHub Actions) | Configured: lint + CPU tests + frontend build |
| Real GPU results | Partial - see §4 |
| README with results and charts | **Not written yet** - waiting on the full sweep |
| Deployment | **Deliberately out of scope** - see §6 |

**Completion: roughly 85%.** What remains is mechanical, plus the learning phase (§7).

---

## 3. Hardware situation

The laptop's **RTX 4060 is dead**. It stopped being detected by Windows after a `0x113`
graphics bugcheck on 11 Sept 2026; a hard reset, BIOS defaults and HP's own diagnostics did
not bring it back, and the machine is out of warranty. Windows last saw the card on
10 Sept 2026 (confirmed from driver-install logs: it received Windows Update drivers on
9 Jan, 27 May and 21 July 2026).

**All GPU measurements therefore run on a free Kaggle T4**, driven by
[`scripts/kaggle_inferno.ipynb`](../scripts/kaggle_inferno.ipynb). This needs no
architectural change: the control plane never touches CUDA, and the worker was always
designed to live on a different machine. See [CLOUD_GPU.md](CLOUD_GPU.md).

Local development is CPU-only and fully functional - the whole test suite, the API, the
worker and the dashboard all run without a GPU.

**Verified Kaggle environment** (fingerprint `8c523dc422b369c4`): Tesla T4 15 GB, driver
580.178.04, PyTorch 2.11.0+cu130, ONNX Runtime 1.32.0 (CUDA EP active), TensorRT 11.5.0.63.

---

## 4. Measured results so far

> Every figure below was measured. Nothing here is estimated or copied. Raw JSON lives in
> the Kaggle session output; it belongs in `results/` once downloaded.

### ResNet-18, batch size 1, Tesla T4

Smoke-run settings (50 iterations, 1 repeat, 20 warmup) - indicative, not the final sweep.

| engine | precision | p50 ms | p99 ms | items/s | GPU MB | cosine vs FP32 |
|---|---|---|---|---|---|---|
| ONNX Runtime | fp16 | 1.24 | 1.28 | 816 | 192 | 1.00000 |
| TensorRT | fp32 | 1.31 | 1.34 | 780 | 194 | 1.00000 |
| ONNX Runtime | fp32 | 2.98 | 3.04 | 337 | 190 | 1.00000 |
| PyTorch | fp32 | 2.97 | 3.35 | 336 | 234 | 1.00000 |
| PyTorch | fp16 | 2.97 | 3.63 | 323 | 188 | 1.00000 |
| TensorRT | fp16 | — | — | — | — | not yet verified |

**Findings worth stating:**

1. **ONNX Runtime FP16 gives 2.43× the throughput of PyTorch FP32** with byte-identical
   top-1 predictions. The optimisation is free in accuracy terms here.
2. **PyTorch FP16 is no faster than PyTorch FP32** (323 vs 336 items/s) while ORT FP16
   more than doubles. At batch 1 eager PyTorch is not limited by arithmetic, so halving
   precision buys nothing; graph fusion is what converts FP16 into real speed.
3. **TensorRT FP32 is 2.3× faster than ONNX Runtime FP32** - pure graph compilation
   (layer fusion, kernel autotuning), with no precision change whatsoever.
4. **Every run throttled**: SM clocks fell 40–60% mid-run on the shared T4, and the
   harness flagged it rather than averaging it away. Results reproduced within ~2% across
   three separate sessions despite this.

### CPU (local, for plumbing verification only)

ResNet-18 on a Ryzen 7 7840HS: ONNX Runtime ~1.6× PyTorch eager. Useful as a check that
the pipeline works end to end; says nothing about GPU performance.

---

## 5. Bugs found and fixed (these are good interview material)

Each of these was caught by the tooling rather than by luck, which is the point.

| # | Symptom | Root cause | Fix |
|---|---|---|---|
| 1 | ONNX Runtime fidelity ≈ 0 vs PyTorch | Untrained models got *different random weights* in the export process and the run process | Seed weight initialisation in the model loader, so every process builds bit-identical weights |
| 2 | "0 configurations on the Pareto frontier" on CPU | A point missing any objective axis (GPU memory is unavailable on CPU) was excluded entirely | Compute the frontier only over axes every candidate has |
| 3 | ONNX export silently used a different exporter on Windows than on Linux | The dynamo exporter prints emoji; a cp1252 console raised `UnicodeEncodeError` and the code fell back to TorchScript | Capture the exporter's output so the choice is a decision, not an accident of the terminal |
| 4 | Risk: ORT silently running on the CPU while labelled a GPU result | ORT falls back to the CPU provider with only a warning if CUDA libraries cannot be loaded | Preload CUDA libs on failure, retry once, and **raise** if the active provider is not CUDA |
| 5 | TensorRT: "Failed to import initializer: fc.bias" | The dynamo exporter writes a 94 KB graph plus a separate 45 MB `.onnx.data`; TensorRT was handed bytes with no directory to resolve them from | Fold weights inline so exports are self-contained, **and** parse from the file path. Also fixed a latent cache bug: the engine cache keyed on a hash that described only the architecture |
| 6 | TensorRT: `BuilderFlag has no attribute FP16` | TensorRT 11 removed weak-typed precision flags entirely | Build FP16 as a **strongly typed** network from the FP16 ONNX graph - which is also fairer, since ORT gets that same graph |

---

## 6. Decisions taken

- **Scope is frozen.** The project is strong enough; more features means more that cannot
  be explained, which makes it worse, not better.
- **No deployment.** A public demo cannot demo the interesting part (no free tier has a
  GPU), dead links age badly, and the architecture already proves the thinking. If a live
  link is ever wanted, build the dashboard statically with results baked in - an hour's
  work, nothing to keep alive. Priority order: README with real results → screenshots →
  write-up → extra features → deployment last.
- **Honest numbers only.** No figure is published unless it was measured, and every result
  carries the environment fingerprint that produced it.
- **Uploads are ONNX-only.** `.pt` checkpoints are pickles, and unpickling executes
  arbitrary code; accepting them would be remote code execution as a feature.

---

## 7. What happens next

### Immediate (mechanical)
1. **On Kaggle:** pull commit `f06a284` or later, re-run the smoke cell, confirm
   TensorRT FP16 builds. *(Rule: always run the pull cell before the bench cell - the
   editable install reads straight from that checkout.)*
2. **Full sweep** (notebook cells 6–7, ~40–60 min): ResNet-50, MobileNetV3, ViT-B/16
   across batch sizes 1/8/16/32.
3. Download the JSON into `results/`, run `inferno import results/<file>.json`, screenshot
   the dashboard.
4. Write the README results section with charts and findings.

### Then (the part that matters most)
**The learning phase.** Claude has been building; Abhinav has not yet studied the code.
Walk through it module by module - harness → engines → recommender → API - until it can be
defended in an interview. Then make one change unaided. A planned `docs/INTERVIEW.md` will
hold the likely questions with answers grounded in the measured numbers above.

### Deliberately deferred
INT8 quantisation, Triton serving benchmarks, `torch.compile` and CUDA Graphs as extra
engines, cross-hardware comparison on a rented GPU.

---

## 8. Commands worth remembering

```bash
inferno env                      # what can this machine actually run?
inferno bench resnet50 --engines pytorch,onnxruntime,tensorrt --precisions fp32,fp16 \
                       --batch-sizes 1,8,16,32
inferno import results/x.json    # load results measured on another machine
inferno api                      # control plane at :8000 (/docs for OpenAPI)
inferno worker                   # GPU worker; polls the API over HTTPS
pytest -q                        # 42 tests, no GPU required
ruff check .
```

Local development installs with `pip install -e ".[cpu,api,dev]"`. On a cloud GPU, install
with **no** extras and add `onnxruntime-gpu tensorrt nvidia-ml-py onnxscript
onnxconverter-common` separately - the image's own CUDA-matched torch must not be
overwritten by the PyPI wheel.

---

## 9. Resume bullets (all measured, all defensible)

- Built **Inferno**, a GPU inference benchmarking and optimisation platform that sweeps
  runtime × precision × batch size and recommends Pareto-optimal deployment configurations
  under latency, memory and accuracy constraints (PyTorch, ONNX Runtime, TensorRT,
  FastAPI, PostgreSQL, React).
- Measured **2.4× throughput and 2.6× lower p99 latency** for ResNet-18 on an NVIDIA T4 by
  moving from PyTorch FP32 to ONNX Runtime FP16 with identical top-1 predictions, and
  **2.3× from TensorRT graph compilation alone** at unchanged precision.
- Designed the measurement harness - device-synchronised timing, warmup, percentile
  latency, NVML telemetry, one isolated process per run - which detected GPU throttling
  (clocks falling 40–60%) and flagged unstable runs instead of averaging them away.
- Architected a pull-based GPU worker with a PostgreSQL `SKIP LOCKED` job queue and
  lease-based crash recovery, keeping the control plane GPU-free so benchmarks run on any
  available hardware.

*(Update the numbers after the full sweep: the figures above are ResNet-18 at batch 1.)*
