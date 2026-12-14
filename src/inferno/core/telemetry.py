"""GPU telemetry sampled with NVML - the same library `nvidia-smi` is built on.

Three things worth knowing before you trust these numbers:

1. `utilization.gpu` is the percentage of *time* in the sampling window during which at
   least one kernel was executing. It is not SM occupancy and not "how much of the GPU
   you are using". One tiny kernel looping forever reads 100%.
2. Memory is read at the *device* level, not per process. Under WSL2, NVML cannot
   report per-process memory at all, so Inferno runs each benchmark alone in a fresh
   process and reports the delta from the pre-CUDA baseline. That delta includes the
   CUDA context (a few hundred MB) - which is honest, since a real deployment pays it.
3. Power and clocks may be unsupported depending on driver/platform. Unsupported metrics
   are recorded as None rather than zero, so they never pollute an average.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

_NVML_LOCK = threading.Lock()


@dataclass
class TelemetrySeries:
    t_ms: list[float] = field(default_factory=list)
    util_pct: list[float | None] = field(default_factory=list)
    mem_mb: list[float | None] = field(default_factory=list)
    sm_clock_mhz: list[float | None] = field(default_factory=list)
    temp_c: list[float | None] = field(default_factory=list)
    power_w: list[float | None] = field(default_factory=list)
    throttle_reasons: set[str] = field(default_factory=set)

    def as_dict(self) -> dict:
        return {
            "t_ms": self.t_ms,
            "util_pct": self.util_pct,
            "mem_mb": self.mem_mb,
            "sm_clock_mhz": self.sm_clock_mhz,
            "temp_c": self.temp_c,
            "power_w": self.power_w,
            "throttle_reasons": sorted(self.throttle_reasons),
        }


_THROTTLE_BITS = [
    ("SwPowerCap", "power cap"),
    ("HwSlowdown", "hw slowdown"),
    ("SwThermalSlowdown", "thermal (sw)"),
    ("HwThermalSlowdown", "thermal (hw)"),
    ("HwPowerBrakeSlowdown", "power brake"),
]


class NvmlSampler:
    """Background sampler. Use as a context manager around the measured phases."""

    def __init__(self, gpu_index: int = 0, interval_s: float = 0.02, enabled: bool = True):
        self.gpu_index = gpu_index
        self.interval_s = interval_s
        self.series = TelemetrySeries()
        self._nvml = None
        self._handle = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._t0 = 0.0
        self.error: str | None = None
        if enabled:
            self._init_nvml()

    # -- lifecycle ---------------------------------------------------------
    def _init_nvml(self) -> None:
        try:
            import pynvml  # provided by the nvidia-ml-py package

            pynvml.nvmlInit()
            self._nvml = pynvml
            self._handle = pynvml.nvmlDeviceGetHandleByIndex(self.gpu_index)
        except Exception as exc:  # no GPU, no driver, WSL without the Windows driver...
            self._nvml = None
            self.error = f"{type(exc).__name__}: {exc}"

    @property
    def available(self) -> bool:
        return self._nvml is not None and self._handle is not None

    def device_memory_used_mb(self) -> float | None:
        if not self.available:
            return None
        try:
            return self._nvml.nvmlDeviceGetMemoryInfo(self._handle).used / 1024**2
        except Exception:
            return None

    def device_info(self) -> dict:
        if not self.available:
            return {}
        n, h = self._nvml, self._handle
        info: dict = {}

        def _try(key, fn, transform=lambda x: x):
            try:
                info[key] = transform(fn())
            except Exception:
                info[key] = None

        _try("gpu_name", lambda: n.nvmlDeviceGetName(h),
             lambda v: v.decode() if isinstance(v, bytes) else v)
        _try("driver_version", lambda: n.nvmlSystemGetDriverVersion(),
             lambda v: v.decode() if isinstance(v, bytes) else v)
        _try("gpu_memory_mb", lambda: n.nvmlDeviceGetMemoryInfo(h).total, lambda v: v / 1024**2)
        _try("compute_capability", lambda: n.nvmlDeviceGetCudaComputeCapability(h),
             lambda v: f"{v[0]}.{v[1]}")
        _try("max_sm_clock_mhz", lambda: n.nvmlDeviceGetMaxClockInfo(h, n.NVML_CLOCK_SM))
        _try("power_limit_w", lambda: n.nvmlDeviceGetEnforcedPowerLimit(h), lambda v: v / 1000)
        return info

    def __enter__(self) -> NvmlSampler:
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    def start(self) -> None:
        if not self.available or self._thread is not None:
            return
        self._t0 = time.perf_counter()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="nvml-sampler", daemon=True)
        self._thread.start()

    def stop(self) -> TelemetrySeries:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=2.0)
            self._thread = None
        return self.series

    # -- sampling ----------------------------------------------------------
    def _loop(self) -> None:
        n, h = self._nvml, self._handle
        s = self.series
        throttle_fn = getattr(n, "nvmlDeviceGetCurrentClocksEventReasons", None) or getattr(
            n, "nvmlDeviceGetCurrentClocksThrottleReasons", None
        )
        while not self._stop.is_set():
            s.t_ms.append((time.perf_counter() - self._t0) * 1000.0)
            s.util_pct.append(self._safe(lambda: float(n.nvmlDeviceGetUtilizationRates(h).gpu)))
            s.mem_mb.append(self._safe(lambda: n.nvmlDeviceGetMemoryInfo(h).used / 1024**2))
            s.sm_clock_mhz.append(
                self._safe(lambda: float(n.nvmlDeviceGetClockInfo(h, n.NVML_CLOCK_SM)))
            )
            s.temp_c.append(
                self._safe(lambda: float(n.nvmlDeviceGetTemperature(h, n.NVML_TEMPERATURE_GPU)))
            )
            s.power_w.append(self._safe(lambda: n.nvmlDeviceGetPowerUsage(h) / 1000.0))
            if throttle_fn is not None:
                bits = self._safe(lambda: throttle_fn(h))
                if bits:
                    for attr, label in _THROTTLE_BITS:
                        mask = getattr(n, f"nvmlClocksEventReason{attr}", None) or getattr(
                            n, f"nvmlClocksThrottleReason{attr}", None
                        )
                        if mask and bits & mask:
                            s.throttle_reasons.add(label)
            self._stop.wait(self.interval_s)

    @staticmethod
    def _safe(fn):
        try:
            return fn()
        except Exception:
            return None
