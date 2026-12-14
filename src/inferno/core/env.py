"""Environment fingerprint.

A benchmark number without its environment is a rumour. Every run stores this blob, and
its hash becomes a queryable dimension, so "ResNet-50 got 12% slower" can be traced to a
driver bump instead of to your code.

All imports are lazy: the API process has none of these libraries installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from typing import Any


def _is_wsl() -> bool:
    if sys.platform != "linux":
        return False
    try:
        with open("/proc/version") as fh:
            return "microsoft" in fh.read().lower()
    except OSError:
        return False


def _torch_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "torch": None,
        "torch_cuda": None,
        "cudnn": None,
        "cuda_available": False,
    }
    try:
        import torch
    except Exception:
        return info
    info["torch"] = torch.__version__
    info["torch_cuda"] = torch.version.cuda
    try:
        info["cuda_available"] = bool(torch.cuda.is_available())
        if info["cuda_available"]:
            info["cudnn"] = torch.backends.cudnn.version()
            info["gpu_name_torch"] = torch.cuda.get_device_name(0)
            major, minor = torch.cuda.get_device_capability(0)
            info["compute_capability_torch"] = f"{major}.{minor}"
    except Exception as exc:
        info["cuda_error"] = f"{type(exc).__name__}: {exc}"
    return info


def _ort_info() -> dict[str, Any]:
    try:
        import onnxruntime as ort
    except Exception:
        return {"onnxruntime": None, "ort_providers": []}
    return {
        "onnxruntime": ort.__version__,
        "ort_providers": list(ort.get_available_providers()),
    }


def _trt_info() -> dict[str, Any]:
    try:
        import tensorrt as trt
    except Exception:
        return {"tensorrt": None}
    return {"tensorrt": trt.__version__}


def collect(gpu_index: int = 0) -> dict[str, Any]:
    from inferno.core.telemetry import NvmlSampler

    info: dict[str, Any] = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "is_wsl": _is_wsl(),
        "hostname": platform.node(),
    }
    info.update(_torch_info())
    info.update(_ort_info())
    info.update(_trt_info())

    sampler = NvmlSampler(gpu_index=gpu_index)
    if sampler.available:
        info["nvml"] = sampler.device_info()
    else:
        info["nvml"] = None
        info["nvml_error"] = sampler.error

    # Anything that meaningfully changes performance belongs in the hash.
    keys = [
        "os", "machine", "cpu", "is_wsl", "torch", "torch_cuda", "cudnn",
        "onnxruntime", "tensorrt", "python",
    ]
    stable = {k: info.get(k) for k in keys}
    nvml = info.get("nvml") or {}
    stable["gpu_name"] = nvml.get("gpu_name") or info.get("gpu_name_torch")
    stable["driver_version"] = nvml.get("driver_version")
    info["fingerprint"] = stable
    info["fingerprint_hash"] = hashlib.sha256(
        json.dumps(stable, sort_keys=True, default=str).encode()
    ).hexdigest()[:16]
    return info


def capability_report(gpu_index: int = 0) -> tuple[dict[str, Any], list[tuple[str, bool, str]]]:
    """(environment, [(check, ok, detail)]) - the body of `inferno env`."""
    info = collect(gpu_index)
    nvml = info.get("nvml") or {}
    providers = info.get("ort_providers") or []
    checks = [
        (
            "PyTorch",
            info.get("torch") is not None,
            f"{info.get('torch')} (built for CUDA {info.get('torch_cuda')})"
            if info.get("torch")
            else "not installed - `uv sync --extra gpu`",
        ),
        (
            "CUDA device visible to PyTorch",
            bool(info.get("cuda_available")),
            info.get("gpu_name_torch")
            or info.get("cuda_error")
            or "torch.cuda.is_available() is False",
        ),
        (
            "ONNX Runtime",
            info.get("onnxruntime") is not None,
            f"{info.get('onnxruntime')} providers={providers}"
            if info.get("onnxruntime")
            else "not installed",
        ),
        (
            "ONNX Runtime CUDA EP",
            "CUDAExecutionProvider" in providers,
            "available"
            if "CUDAExecutionProvider" in providers
            else "missing - install onnxruntime-gpu and matching CUDA/cuDNN libs",
        ),
        (
            "TensorRT",
            info.get("tensorrt") is not None,
            info.get("tensorrt") or "not installed - `uv sync --extra gpu`",
        ),
        (
            "NVML telemetry",
            bool(nvml),
            f"{nvml.get('gpu_name')} driver {nvml.get('driver_version')} "
            f"{(nvml.get('gpu_memory_mb') or 0):.0f} MB"
            if nvml
            else str(info.get("nvml_error")),
        ),
    ]
    if info.get("is_wsl"):
        checks.append(
            (
                "WSL2 detected",
                True,
                "per-process GPU memory is unavailable here; Inferno uses device-level deltas",
            )
        )
    if os.environ.get("CUDA_VISIBLE_DEVICES") is not None:
        checks.append(("CUDA_VISIBLE_DEVICES", True, os.environ["CUDA_VISIBLE_DEVICES"]))
    return info, checks
