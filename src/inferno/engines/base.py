"""The engine interface every runtime must implement.

The split into prepare / set_input / infer / sync is what makes a fair comparison
possible:

    prepare()      everything you pay once at deploy time (export, build, load).
                   Measured, but never mixed into latency.
    set_input()    stage one batch on the device. Done once, outside the timed loop, so
                   no engine is charged for host->device copies that another avoids.
    infer()        enqueue exactly one forward pass. May return before the GPU is done.
    sync()         block until the device has finished. The timer stops after this.

Any engine that cannot honour that contract does not belong in the comparison.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from inferno.core.config import Device, EngineName, RunConfig


class EngineUnsupported(RuntimeError):
    """Raised when a config cannot run here (missing library, wrong device, no graph)."""


@dataclass
class PrepareInfo:
    """The one-off cost of getting this engine ready to serve."""

    build_time_ms: float = 0.0
    artifact_path: str | None = None
    cache_hit: bool = False
    details: dict = field(default_factory=dict)


class InferenceEngine(ABC):
    name: ClassVar[EngineName]

    def __init__(self, cfg: RunConfig):
        self.cfg = cfg

    # -- capability --------------------------------------------------------
    @classmethod
    @abstractmethod
    def availability(cls, device: Device) -> tuple[bool, str]:
        """(usable, human readable detail) - checked before a job is queued."""

    # -- lifecycle ---------------------------------------------------------
    @abstractmethod
    def prepare(self) -> PrepareInfo: ...

    @abstractmethod
    def set_input(self, batch: np.ndarray) -> None: ...

    @abstractmethod
    def infer(self) -> None: ...

    @abstractmethod
    def sync(self) -> None: ...

    @abstractmethod
    def fetch_outputs(self) -> np.ndarray:
        """Primary output as a host array, for the fidelity check."""

    def framework_memory_mb(self) -> float | None:
        """What the runtime itself thinks it allocated. Only comparable within a runtime."""
        return None

    def close(self) -> None:
        return None

    def __enter__(self) -> InferenceEngine:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
