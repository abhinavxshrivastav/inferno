# Setup: Windows → WSL2 → CUDA → your first benchmark

Written for the machine this project was scaffolded on: a Windows 11 laptop with an
**NVIDIA RTX 4060 Laptop GPU (8 GB, Ada Lovelace, compute capability 8.9)** and an AMD
integrated GPU. Adapt the GPU-specific bits if yours differs.

Budget 2–3 hours, mostly waiting on downloads and one reboot.

---

## 0. Wake the discrete GPU up

On a fresh check of this machine, Windows reported the RTX 4060 with status `Unknown` and
`nvidia-smi` failed. That is the signature of a laptop running in **Eco / integrated-GPU-only
mode**, where the dGPU is switched off the PCIe bus entirely.

1. Open your laptop vendor's control app (Armoury Crate, G-Helper, Lenovo Vantage, MSI
   Center, Alienware Command Center…) and switch the GPU mode to **Standard / Hybrid /
   Optimus** (not Eco, not "iGPU only"). Some laptops need a reboot to apply it.
2. Plug in the AC adapter. Benchmarking on battery is meaningless: the GPU's power limit
   drops, and every number you collect describes the battery, not the model.
3. Set Windows → Settings → System → Power → **Best performance**.
4. Verify in PowerShell:
   ```powershell
   nvidia-smi
   ```
   You should see the RTX 4060, the driver version and 8 GB of memory. If it still fails,
   install the latest NVIDIA driver (Game Ready or Studio, either is fine) and retry.

## 1. Install WSL2

TensorRT, Triton and vLLM are Linux-first, and production inference runs on Linux. You
want the same environment, not an approximation of it.

```powershell
wsl --install -d Ubuntu-24.04
```

Reboot when it asks, then create your Linux user.

> **Do not install an NVIDIA driver inside WSL.** The Windows driver already exposes the
> GPU to Linux through `/usr/lib/wsl/lib`. Installing a Linux driver on top is the single
> most common way to break CUDA in WSL.

Check from inside Ubuntu:

```bash
nvidia-smi          # must list the RTX 4060
```

## 2. Docker (optional for now, needed for Postgres and Triton later)

Install **Docker Desktop**, enable the WSL2 backend, and enable integration with your
Ubuntu distro. Then confirm containers can see the GPU:

```bash
docker run --rm -it --gpus=all nvcr.io/nvidia/k8s/cuda-sample:nbody nbody -gpu -benchmark
```

## 3. Get the code onto the Linux filesystem

**Keep the working clone out of `/mnt/c`.** Cross-filesystem I/O is slow, and if the
folder is inside OneDrive it will also try to sync your virtualenv, `node_modules` and
multi-gigabyte TensorRT engines.

```bash
mkdir -p ~/code && cd ~/code
git clone /mnt/c/Users/<you>/OneDrive/projects/infrencing inferno    # or clone from GitHub
cd inferno
```

## 4. Python and dependencies

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh      # uv: fast installs + a lockfile
source ~/.bashrc
uv python install 3.12
uv sync --extra gpu --extra api --extra dev
```

Python 3.12 rather than the newest release: torch, onnxruntime-gpu and tensorrt all ship
wheels for it. `--extra gpu` and `--extra cpu` are mutually exclusive - `onnxruntime` and
`onnxruntime-gpu` install the same module and silently shadow each other.

## 5. Check what the machine can actually do

```bash
uv run inferno env
```

Every line should be OK:

```
PyTorch                        OK  2.x (built for CUDA 12.x)
CUDA device visible to PyTorch OK  NVIDIA GeForce RTX 4060 Laptop GPU
ONNX Runtime                   OK  1.x providers=['TensorrtExecutionProvider', 'CUDAExecutionProvider', ...]
ONNX Runtime CUDA EP           OK  available
TensorRT                       OK  10.x
NVML telemetry                 OK  NVIDIA GeForce RTX 4060 Laptop GPU driver 5xx 8188 MB
WSL2 detected                  OK  per-process GPU memory is unavailable here; Inferno uses device-level deltas
```

Common failures:

| Symptom | Cause and fix |
|---|---|
| `CUDA device visible to PyTorch` fails | dGPU still in Eco mode, or a CPU-only torch wheel was installed. `uv sync --extra gpu` (not `--extra cpu`). |
| `ONNX Runtime CUDA EP` missing | `onnxruntime` (CPU) shadowing `onnxruntime-gpu`, or CUDA/cuDNN libraries not loadable. Uninstall the CPU build; import torch before onnxruntime, or call `onnxruntime.preload_dlls()`. |
| `TensorRT not installed` | `uv sync --extra gpu`. The pip package is `tensorrt-cu12` - match your CUDA major version. |
| NVML unavailable | Usually the Eco-mode problem again. |

## 6. Run the tests

```bash
uv run pytest              # CPU tests: the plumbing, the maths, the API
uv run pytest -m gpu       # the CUDA + TensorRT paths
```

## 7. Your first real benchmark

Start small, then scale up. The first TensorRT build takes minutes (it is timing
candidate kernels on *your* GPU); afterwards it is cached.

```bash
# smoke test: one engine, one batch size
uv run inferno bench resnet18 --engines pytorch --precisions fp32 --batch-sizes 1

# the real thing
uv run inferno bench resnet50 \
    --engines pytorch,onnxruntime,tensorrt \
    --precisions fp32,fp16 \
    --batch-sizes 1,8,16,32 \
    --cooldown 5 \
    --gpu-hourly-usd 0.50
```

`--cooldown 5` matters on a laptop: it gives the GPU a few seconds between repeats so
thermal drift does not masquerade as a slower engine.

## 8. The platform

```bash
docker compose up -d db        # Postgres; skip it and SQLite is used instead
export INFERNO_DATABASE_URL=postgresql+psycopg://inferno:inferno@localhost:5432/inferno
export INFERNO_WORKER_TOKEN=$(openssl rand -hex 16)

uv run inferno api             # http://127.0.0.1:8000/docs
uv run inferno worker          # in a second terminal, on the machine with the GPU

cd frontend && npm install && npm run dev      # http://localhost:5173
```

## 9. Before you trust any number

- benchmark on AC power, in performance mode, with the laptop's vents clear;
- close other GPU consumers (games, browsers with hardware acceleration, Stable
  Diffusion…) - Inferno warns when the GPU is not idle at the start of a run, because a
  device-level memory measurement is only meaningful on an idle device;
- treat a run flagged **noisy** (latency CV above 5%) or **throttling** as a draft;
- read [METHODOLOGY.md](METHODOLOGY.md) before putting any of these numbers in a README,
  a report, or a resume.
