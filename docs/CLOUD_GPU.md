# Running Inferno on a cloud GPU

Inferno's whole architecture assumes the GPU is somewhere else: the control plane never
touches CUDA, and the worker only makes outbound calls. That design pays off when you have
no local NVIDIA GPU at all - a borrowed cloud GPU runs the measurements and the results are
indistinguishable from local ones, because every run carries the environment fingerprint
that produced it.

There are two ways to use one, depending on what you want out of it.

## 1. Notebook (simplest): [`scripts/kaggle_inferno.ipynb`](../scripts/kaggle_inferno.ipynb)

Upload the notebook to [kaggle.com/code](https://www.kaggle.com/code), set **Accelerator:
GPU T4**, set **Internet: On**, point `REPO_URL` at your repository and run it. It installs
Inferno, checks every engine, runs a smoke sweep, then the full matrix, and prints a summary
table. Download the JSON from the Output panel and commit it under `results/`.

Kaggle currently gives roughly 30 GPU-hours a week on a **T4** (Turing, SM 7.5, 16 GB), which
is more than enough: a 24-run ResNet-50 sweep takes well under an hour, most of it TensorRT
build time. Google Colab works the same way but with shorter, less predictable sessions.

**Why a notebook and not the worker?** No API to call, no tunnel, no token - one file, and
the results come back as JSON. It is the fastest route to real numbers.

**Install note.** The notebook installs Inferno with *no* extras, then adds
`onnxruntime-gpu`, `tensorrt` and `nvidia-ml-py` on top. Kaggle's image already ships torch
and torchvision built against its own CUDA; installing the `gpu` extra would pull the PyPI
torch wheel over the top, costing a ~2.5 GB download and risking two CUDA runtimes in one
process. Inferno's core dependencies deliberately exclude torch for exactly this reason.

## 2. Worker (the real architecture): `inferno worker`

Run the API and dashboard wherever you like, and run the worker on the cloud GPU. It polls
for jobs over HTTPS, so the GPU machine needs no inbound ports.

```bash
# on the GPU machine
export INFERNO_API_URL=https://your-api.example.com
export INFERNO_WORKER_TOKEN=...        # must match the API's
inferno worker --name kaggle-t4
```

This is worth doing once for the story it tells in an interview - one dashboard, several
GPUs, jobs routed to whichever worker matches - but the notebook is the right tool for
simply collecting results.

## Reading results from borrowed hardware

State the caveats next to the numbers; they are part of being honest about measurement, and
Inferno records most of them for you:

- **Shared infrastructure.** Cloud GPUs sit in racks with neighbours and aggressive thermal
  and power limits. The harness samples SM clocks and throttle reasons and flags a run whose
  clocks fall more than 15%, or whose latency coefficient of variation exceeds 5%. Treat a
  flagged run as a measurement to repeat, not a result to publish.
- **The GPU decides what the numbers mean.** A T4 is Turing: FP16 Tensor Cores yes, FP8 no.
  A P100 (which Kaggle sometimes allocates) has no usable FP16 path at all, so an FP16 result
  there says nothing about a modern GPU. Check the `nvidia-smi` output in the first cell.
- **Comparisons only hold within one fingerprint.** `environment.fingerprint_hash` in each
  JSON identifies the exact hardware and library stack. Never put a T4 number and a laptop
  number in the same column without labelling both.
- **Session limits.** Long sweeps can outlive a free session. Run the models as separate
  commands (as the notebook does) so a cut-off session still leaves finished JSON behind.

## Cost, if you outgrow free tiers

Renting an hour of a T4, L4 or A10G from a GPU marketplace costs roughly the price of a
coffee, and gives a second data point on different hardware - which turns "TensorRT was
faster" into "TensorRT was faster on both, by different margins, and here is why". Tear the
instance down afterwards; idle GPU instances bill by the hour whether or not you use them.
