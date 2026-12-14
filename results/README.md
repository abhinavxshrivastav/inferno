# Results

Exported sweeps live here as JSON (`inferno bench ... --out results/<name>.json`), and the
README's tables and charts are built from them.

**Nothing is committed here yet, on purpose.** The numbers in this repository must come
from runs on hardware that is named alongside them, with the environment fingerprint the
run recorded. Numbers copied from a vendor blog post, or "expected" numbers written before
the GPU was switched on, are worse than an empty table - they are the one thing that makes
a benchmarking project worthless.

When you do publish a sweep, include:

- the model, and whether the weights were trained or random;
- the full environment block (GPU, driver, CUDA, torch / ORT / TensorRT versions, OS, WSL);
- the measurement parameters (warmup, iterations, repeats, cooldown);
- any run flagged noisy or throttled - and say so;
- what the result *means*, not just what it is.

`results/raw/` is git-ignored: keep the per-iteration dumps locally, commit the summaries.
