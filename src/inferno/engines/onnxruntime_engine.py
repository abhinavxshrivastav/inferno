"""ONNX Runtime - the portable middle ground.

Two traps this adapter exists to avoid:

1. **Silent CPU fallback.** If the CUDA/cuDNN libraries cannot be loaded, ORT logs a
   warning and happily runs the whole graph on the CPU. Your "GPU benchmark" is then a
   CPU benchmark that is 20x slower, and nothing failed. We assert the active provider
   and raise instead.
2. **Hidden host copies.** `session.run(None, {"input": numpy_array})` copies the input
   to the GPU and the output back on *every* call. That is a legitimate thing to measure,
   but it is not what PyTorch-with-a-GPU-tensor measures. We use I/O binding so the
   compared number is compute only.
"""

from __future__ import annotations

import contextlib
import time
from typing import ClassVar

import numpy as np

from inferno.core.config import Device, EngineName, Precision, RunConfig
from inferno.engines.base import InferenceEngine, PrepareInfo
from inferno.settings import settings


class OnnxRuntimeEngine(InferenceEngine):
    name: ClassVar[EngineName] = EngineName.ONNXRUNTIME

    def __init__(self, cfg: RunConfig):
        super().__init__(cfg)
        self._ort = None
        self._sess = None
        self._binding = None
        self._input_name = cfg.model.input_name
        self._device_type = "cuda" if cfg.device == "cuda" else "cpu"

    @classmethod
    def availability(cls, device: Device = "cuda") -> tuple[bool, str]:
        try:
            import onnxruntime as ort
        except Exception as exc:
            return False, f"onnxruntime not installed ({exc})"
        providers = ort.get_available_providers()
        if device == "cuda" and "CUDAExecutionProvider" not in providers:
            return False, (
                f"onnxruntime {ort.__version__} has no CUDAExecutionProvider "
                f"(available: {providers}) - install onnxruntime-gpu"
            )
        return True, f"onnxruntime {ort.__version__}"

    def prepare(self) -> PrepareInfo:
        import onnxruntime as ort

        from inferno.models.export import ensure_onnx

        cfg = self.cfg
        self._ort = ort
        t0 = time.perf_counter()

        artifact = ensure_onnx(cfg.model, precision=cfg.precision, batch_sizes=(cfg.batch_size,))
        self._input_name = artifact.input_name

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3

        notes: dict = {"onnx": str(artifact.path), "onnx_cache_hit": artifact.cache_hit}
        sess = None
        if cfg.device == "cuda":
            cuda_opts: dict = {
                "device_id": settings.gpu_index,
                # Same fairness rule as the PyTorch engine: strict FP32 means no TF32.
                "use_tf32": 1 if cfg.precision is Precision.TF32 else 0,
            }
            providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
            try:
                sess = ort.InferenceSession(str(artifact.path), so, providers=providers)
            except Exception as exc:
                # `use_tf32` only exists on newer ORT builds; retry without it but say so.
                notes["use_tf32_supported"] = False
                notes["use_tf32_error"] = str(exc)[:200]
                providers = [
                    ("CUDAExecutionProvider", {"device_id": settings.gpu_index}),
                    "CPUExecutionProvider",
                ]
                sess = ort.InferenceSession(str(artifact.path), so, providers=providers)
        else:
            sess = ort.InferenceSession(str(artifact.path), so, providers=["CPUExecutionProvider"])

        active = sess.get_providers()
        notes["providers"] = active
        if cfg.device == "cuda" and active[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                "ONNX Runtime fell back to "
                f"{active}: the session is not running on the GPU. Check that "
                "onnxruntime-gpu is installed and its CUDA/cuDNN libraries are loadable "
                "(import torch first, or call onnxruntime.preload_dlls())."
            )

        self._sess = sess
        self._binding = sess.io_binding()
        build_ms = (time.perf_counter() - t0) * 1000
        return PrepareInfo(
            build_time_ms=build_ms,
            artifact_path=str(artifact.path),
            cache_hit=artifact.cache_hit,
            details=notes,
        )

    def set_input(self, batch: np.ndarray) -> None:
        ort = self._ort
        x = np.ascontiguousarray(batch, dtype=np.float32)
        # The tensor lives on the device for the whole measurement; infer() never copies.
        self._x_ort = ort.OrtValue.ortvalue_from_numpy(x, self._device_type, settings.gpu_index)
        self._binding.clear_binding_inputs()
        self._binding.clear_binding_outputs()
        self._binding.bind_ortvalue_input(self._input_name, self._x_ort)
        for out in self._sess.get_outputs():
            self._binding.bind_output(out.name, self._device_type, settings.gpu_index)

    def infer(self) -> None:
        self._sess.run_with_iobinding(self._binding)

    def sync(self) -> None:
        # ORT already synchronises its provider at the end of Run; this is belt and braces
        # and costs nothing measurable.
        with contextlib.suppress(Exception):
            self._binding.synchronize_outputs()

    def fetch_outputs(self) -> np.ndarray:
        outputs = self._binding.copy_outputs_to_cpu()
        return np.asarray(outputs[0], dtype=np.float32)

    def close(self) -> None:
        self._binding = None
        self._sess = None
        self._x_ort = None
