"""PyTorch eager mode - the baseline everybody actually deploys first.

This is the "did you even try optimising?" reference point. Every other number in a
report is only meaningful relative to it, which is why it must be measured honestly:
eval mode, inference_mode, cuDNN autotuning on, and TF32 explicitly controlled.
"""

from __future__ import annotations

import contextlib
import time
from typing import ClassVar

import numpy as np

from inferno.core.config import Device, EngineName, Precision, RunConfig
from inferno.engines.base import EngineUnsupported, InferenceEngine, PrepareInfo


def configure_tf32(torch, allow: bool) -> None:
    """TF32 is a 19-bit-mantissa 'FP32' that runs on Tensor Cores.

    PyTorch enables it for cuDNN convolutions by default, so an uncontrolled "FP32"
    baseline is really TF32 on any Ampere-or-newer GPU - and every speedup measured
    against it is understated. Inferno sets it explicitly instead of inheriting a default.
    """
    try:
        torch.backends.cuda.matmul.allow_tf32 = allow
        torch.backends.cudnn.allow_tf32 = allow
    except Exception:  # pragma: no cover - very old/new torch
        pass


class PyTorchEngine(InferenceEngine):
    name: ClassVar[EngineName] = EngineName.PYTORCH

    def __init__(self, cfg: RunConfig):
        super().__init__(cfg)
        self._torch = None
        self._model = None
        self._x = None
        self._out = None
        self._ctx = None

    @classmethod
    def availability(cls, device: Device = "cuda") -> tuple[bool, str]:
        try:
            import torch
        except Exception as exc:
            return False, f"torch not installed ({exc})"
        if device == "cuda" and not torch.cuda.is_available():
            return False, f"torch {torch.__version__} sees no CUDA device"
        return True, f"torch {torch.__version__}"

    def prepare(self) -> PrepareInfo:
        import torch

        from inferno.models.zoo import load_torch_model

        cfg = self.cfg
        if cfg.model.source != "zoo":
            raise EngineUnsupported(
                "the PyTorch engine needs a Python model definition; this model was "
                "uploaded as ONNX, so only ONNX Runtime and TensorRT can run it"
            )

        t0 = time.perf_counter()
        self._torch = torch
        torch.manual_seed(cfg.seed)
        configure_tf32(torch, allow=cfg.precision is Precision.TF32)
        # Let cuDNN benchmark its algorithms; the warmup phase absorbs the search cost.
        torch.backends.cudnn.benchmark = True

        model = load_torch_model(cfg.model.name, pretrained=cfg.model.pretrained)
        model.eval()
        model.to(cfg.device)
        if cfg.precision is Precision.FP16:
            model.half()

        # Entered once and held: re-entering per call would add measurable Python overhead
        # to a sub-millisecond measurement.
        self._ctx = torch.inference_mode()
        self._ctx.__enter__()
        self._model = model

        if cfg.device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        build_ms = (time.perf_counter() - t0) * 1000
        return PrepareInfo(
            build_time_ms=build_ms,
            details={
                "mode": "eager",
                "tf32": cfg.precision is Precision.TF32,
                "cudnn_benchmark": True,
                "params": sum(p.numel() for p in model.parameters()),
            },
        )

    def set_input(self, batch: np.ndarray) -> None:
        torch = self._torch
        x = torch.from_numpy(np.ascontiguousarray(batch)).to(self.cfg.device)
        if self.cfg.precision is Precision.FP16:
            x = x.half()
        self._x = x

    def infer(self) -> None:
        self._out = self._model(self._x)

    def sync(self) -> None:
        if self.cfg.device == "cuda":
            self._torch.cuda.synchronize()

    def fetch_outputs(self) -> np.ndarray:
        out = self._out
        if isinstance(out, (list, tuple)):
            out = out[0]
        elif isinstance(out, dict):
            out = next(iter(out.values()))
        return out.detach().float().cpu().numpy()

    def framework_memory_mb(self) -> float | None:
        if self.cfg.device != "cuda" or self._torch is None:
            return None
        # NOTE: this only sees PyTorch's own caching allocator. It is *not* comparable to
        # ONNX Runtime or TensorRT numbers - that is what the NVML device delta is for.
        return self._torch.cuda.max_memory_allocated() / 1024**2

    def close(self) -> None:
        if self._ctx is not None:
            with contextlib.suppress(Exception):
                self._ctx.__exit__(None, None, None)
            self._ctx = None
        self._model = self._x = self._out = None
        if self._torch is not None and self.cfg.device == "cuda":
            with contextlib.suppress(Exception):
                self._torch.cuda.empty_cache()
