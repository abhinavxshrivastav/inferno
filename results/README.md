# Results

Exported sweeps live here as JSON (`inferno bench ... --out results/<name>.json`), and the
README's tables and charts are built from them.

Every number in this repository comes from a run on hardware named alongside it, carrying
the environment fingerprint that run recorded. Numbers copied from a vendor blog post, or
"expected" numbers written before the GPU was switched on, are worse than an empty table -
they are the one thing that makes a benchmarking project worthless.

## Committed sweeps

| file | hardware | what it is |
|---|---|---|
| [`cpu-baseline-resnet18.json`](cpu-baseline-resnet18.json) | AMD Ryzen 7 7840HS, CPU only | PyTorch vs ONNX Runtime, FP32, batch 1/4/8. Verifies the full pipeline - export, reference pass, harness, fidelity, recommender - end to end without a GPU. **Says nothing about GPU performance.** |

GPU sweeps measured on a Tesla T4 land here as they are produced; the README's results
table is built from them. Load any file into the dashboard with
`inferno import results/<file>.json`.

## What a published sweep must include

- the model, and whether the weights were trained or random;
- the full environment block (GPU, driver, CUDA, torch / ORT / TensorRT versions, OS, WSL);
- the measurement parameters (warmup, iterations, repeats, cooldown);
- any run flagged noisy or throttled - and say so;
- what the result *means*, not just what it is.

`results/raw/` is git-ignored: keep the per-iteration dumps locally, commit the summaries.
