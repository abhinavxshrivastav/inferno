"""Static capability table.

Kept import-free on purpose: the API process (which has neither torch nor TensorRT
installed) still needs to know that `pytorch + int8` is not a runnable combination so it
can reject or skip it at submit time, instead of queueing a job that will fail on the GPU.
"""

from __future__ import annotations

from inferno.core.config import Device, EngineName, Precision

# What each runtime can do in Inferno today.
SUPPORTED_PRECISIONS: dict[EngineName, frozenset[Precision]] = {
    EngineName.PYTORCH: frozenset({Precision.FP32, Precision.TF32, Precision.FP16}),
    EngineName.ONNXRUNTIME: frozenset({Precision.FP32, Precision.TF32, Precision.FP16}),
    EngineName.TENSORRT: frozenset({Precision.FP32, Precision.TF32, Precision.FP16}),
}

SUPPORTED_DEVICES: dict[EngineName, frozenset[str]] = {
    EngineName.PYTORCH: frozenset({"cuda", "cpu"}),
    EngineName.ONNXRUNTIME: frozenset({"cuda", "cpu"}),
    EngineName.TENSORRT: frozenset({"cuda"}),  # TensorRT is NVIDIA-only, by definition
}

# TF32 and FP16 are GPU compute modes; on CPU they are either unsupported or emulated so
# slowly that the number would be misleading.
CUDA_ONLY_PRECISIONS = frozenset({Precision.TF32, Precision.FP16, Precision.INT8})


def skip_reason(engine: EngineName, precision: Precision, device: Device) -> str | None:
    """Return why this combination cannot run, or None if it can."""
    if device not in SUPPORTED_DEVICES[engine]:
        return f"{engine} does not support device={device}"
    if precision not in SUPPORTED_PRECISIONS[engine]:
        return f"{engine} does not support {precision} yet"
    if device == "cpu" and precision in CUDA_ONLY_PRECISIONS:
        return f"{precision} is a GPU compute mode; not measured on CPU"
    return None
