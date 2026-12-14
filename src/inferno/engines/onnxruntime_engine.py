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


def _preload_cuda_libraries() -> dict:
    """Load CUDA/cuDNN into this process so ORT's CUDA provider can resolve them.

    Two mechanisms, both best effort: ORT's own `preload_dlls()` (which knows about the
    `nvidia-*` pip wheels), and importing torch, whose import pulls the same libraries in.
    Returns what worked, for the run's report.
    """
    outcome: dict = {}
    try:
        import onnxruntime as ort

        if hasattr(ort, "preload_dlls"):
            ort.preload_dlls()
            outcome["ort_preload_dlls"] = "ok"
        else:
            outcome["ort_preload_dlls"] = "unavailable in this onnxruntime build"
    except Exception as exc:
        outcome["ort_preload_dlls"] = f"{type(exc).__name__}: {exc}"[:160]
    try:
        import torch

        torch.cuda.is_available()  # forces the driver + library load, creates no context
        outcome["torch_cuda_libs"] = "ok"
    except Exception as exc:
        outcome["torch_cuda_libs"] = f"{type(exc).__name__}: {exc}"[:160]
    return outcome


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
        if cfg.device == "cuda":
            sess = self._cuda_session(ort, artifact.path, so, notes)
        else:
            sess = ort.InferenceSession(str(artifact.path), so, providers=["CPUExecutionProvider"])
            notes["providers"] = sess.get_providers()

        self._sess = sess
        self._binding = sess.io_binding()
        build_ms = (time.perf_counter() - t0) * 1000
        return PrepareInfo(
            build_time_ms=build_ms,
            artifact_path=str(artifact.path),
            cache_hit=artifact.cache_hit,
            details=notes,
        )

    def _cuda_session(self, ort, path, so, notes: dict):
        """Build a CUDA session, rescuing the common "libraries not findable" failure.

        `onnxruntime-gpu` dynamically loads CUDA and cuDNN at session creation. On a stock
        pip install - Kaggle, Colab, WSL - those shared libraries often live inside the
        `nvidia-*` wheels that torch brought in, where ORT does not look by default. The
        symptom is not an error: ORT logs a warning, drops to the CPU provider, and you
        measure a CPU benchmark believing it is a GPU one.

        The fix is to load them into the process first. We only do that *after* a plain
        attempt has failed, because preloading pulls torch's CUDA libraries into an
        otherwise torch-free process and would inflate this run's device-memory delta.
        Clean measurement first, rescue second - and `preloaded` is recorded either way so
        the report says which happened.
        """
        cuda_opts = {
            "device_id": settings.gpu_index,
            # Same fairness rule as the PyTorch engine: strict FP32 means no TF32.
            "use_tf32": 1 if self.cfg.precision is Precision.TF32 else 0,
        }

        def attempt():
            try:
                providers = [("CUDAExecutionProvider", cuda_opts), "CPUExecutionProvider"]
                return ort.InferenceSession(str(path), so, providers=providers)
            except Exception as exc:
                # `use_tf32` only exists on newer ORT builds; retry without it but say so.
                notes["use_tf32_supported"] = False
                notes["use_tf32_error"] = str(exc)[:200]
                providers = [
                    ("CUDAExecutionProvider", {"device_id": settings.gpu_index}),
                    "CPUExecutionProvider",
                ]
                return ort.InferenceSession(str(path), so, providers=providers)

        sess = None
        notes["preloaded"] = False
        with contextlib.suppress(Exception):
            sess = attempt()
        if sess is None or sess.get_providers()[0] != "CUDAExecutionProvider":
            notes["preloaded"] = True
            notes["preload"] = _preload_cuda_libraries()
            sess = attempt()

        active = sess.get_providers()
        notes["providers"] = active
        if active[0] != "CUDAExecutionProvider":
            raise RuntimeError(
                f"ONNX Runtime fell back to {active}: the session is not running on the "
                "GPU, so any number from it would be a CPU measurement wearing a GPU "
                f"label. Preload attempt: {notes.get('preload')}. Check that "
                "onnxruntime-gpu (not onnxruntime) is installed and that its CUDA/cuDNN "
                "major versions match this build."
            )
        return sess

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
