"""Engine lookup. Imports are deferred so that a machine without TensorRT can still
list, plan and report on TensorRT runs - it just cannot execute them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from inferno.core.config import Device, EngineName

if TYPE_CHECKING:
    from inferno.engines.base import InferenceEngine


def get_engine_class(name: EngineName | str) -> type[InferenceEngine]:
    name = EngineName(name)
    if name is EngineName.PYTORCH:
        from inferno.engines.pytorch_engine import PyTorchEngine

        return PyTorchEngine
    if name is EngineName.ONNXRUNTIME:
        from inferno.engines.onnxruntime_engine import OnnxRuntimeEngine

        return OnnxRuntimeEngine
    if name is EngineName.TENSORRT:
        from inferno.engines.tensorrt_engine import TensorRTEngine

        return TensorRTEngine
    raise ValueError(f"unknown engine: {name}")


def engine_availability(name: EngineName | str, device: Device = "cuda") -> tuple[bool, str]:
    try:
        cls = get_engine_class(name)
    except Exception as exc:  # pragma: no cover - defensive
        return False, f"{type(exc).__name__}: {exc}"
    try:
        return cls.availability(device)
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def all_availability(device: Device = "cuda") -> dict[str, tuple[bool, str]]:
    return {str(e): engine_availability(e, device) for e in EngineName}
