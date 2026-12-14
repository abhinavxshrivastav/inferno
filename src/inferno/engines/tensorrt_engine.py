"""TensorRT - NVIDIA's inference compiler.

Mental model: ONNX is source code, a TensorRT engine (`.plan`) is a binary compiled for
one GPU architecture and one TensorRT version. The builder fuses layers, picks a kernel
("tactic") for each one by *timing candidates on this machine*, plans memory reuse and
selects per-layer precision. That is why a build takes minutes, why the result is not
portable, and why it is usually the fastest thing you can run on an NVIDIA GPU.

Consequences encoded here:
  * engines are cached under a key that includes the ONNX hash, precision, shape profile,
    TensorRT version and GPU name - anything else would silently reuse a wrong binary;
  * a timing cache is kept so rebuilds skip most of the tactic search;
  * build time is reported separately, because it is a real deployment cost;
  * device buffers are plain torch CUDA tensors, so no pycuda dependency is needed.
"""

from __future__ import annotations

import hashlib
import time
from pathlib import Path
from typing import ClassVar

import numpy as np

from inferno.core.config import Device, EngineName, Precision, RunConfig
from inferno.engines.base import InferenceEngine, PrepareInfo
from inferno.settings import settings


def _np_to_torch_dtype(torch, np_dtype):
    return torch.from_numpy(np.zeros(1, dtype=np_dtype)).dtype


class TensorRTEngine(InferenceEngine):
    name: ClassVar[EngineName] = EngineName.TENSORRT

    def __init__(self, cfg: RunConfig):
        super().__init__(cfg)
        self._trt = None
        self._torch = None
        self._engine = None
        self._context = None
        self._stream = None
        self._tensors: dict[str, object] = {}
        self._input_name = cfg.model.input_name
        self._output_names: list[str] = []

    @classmethod
    def availability(cls, device: Device = "cuda") -> tuple[bool, str]:
        if device != "cuda":
            return False, "TensorRT only runs on NVIDIA GPUs"
        try:
            import tensorrt as trt
        except Exception as exc:
            return False, f"tensorrt not installed ({exc})"
        try:
            import torch

            if not torch.cuda.is_available():
                return False, "no CUDA device visible to torch (used for TensorRT I/O buffers)"
        except Exception as exc:
            return False, f"torch not installed ({exc}) - needed for TensorRT I/O buffers"
        return True, f"tensorrt {trt.__version__}"

    # -- build -------------------------------------------------------------
    def _wants_strong_typing(self, trt) -> bool:
        """Should this run build a strongly typed network from a typed graph?

        Only FP16 needs the decision. TensorRT 11 removed `BuilderFlag.FP16` altogether,
        so there strong typing is the only route; on TensorRT 10 both exist and we still
        prefer it, so results do not change meaning when the library is upgraded.
        """
        if self.cfg.precision is not Precision.FP16:
            return False
        if hasattr(trt.NetworkDefinitionCreationFlag, "STRONGLY_TYPED"):
            return True
        if hasattr(trt.BuilderFlag, "FP16"):  # pragma: no cover - TensorRT 8.x
            return False
        raise RuntimeError(
            f"tensorrt {trt.__version__} offers neither a STRONGLY_TYPED network nor "
            "BuilderFlag.FP16, so this build cannot produce an FP16 engine"
        )

    def _cache_key(self, onnx_sha: str, profile: tuple[int, int, int]) -> str:
        import tensorrt as trt
        import torch

        parts = [
            onnx_sha,
            str(self.cfg.precision),
            "x".join(map(str, profile)),
            f"trt{trt.__version__}",
            torch.cuda.get_device_name(settings.gpu_index),
            f"ws{self.cfg.trt_workspace_mb}",
        ]
        return hashlib.sha256("|".join(parts).encode()).hexdigest()[:24]

    def _build_plan(
        self, onnx_path: Path, profile: tuple[int, int, int], strongly_typed: bool
    ) -> bytes:
        import tensorrt as trt

        cfg = self.cfg
        logger = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(logger)

        flags = 0
        if int(trt.__version__.split(".")[0]) < 10:  # pragma: no cover - legacy TRT
            flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
        if strongly_typed:
            flags |= 1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
        network = builder.create_network(flags)

        parser = trt.OnnxParser(network, logger)
        # parse_from_file, not parse(bytes): the file path is how TensorRT resolves weights
        # that live *outside* the .onnx file. Exporters move large initializers into a
        # sibling data file, and a parser handed only the bytes has no directory to look
        # in - it then fails on the first such weight with a message that blames the
        # tensor rather than the missing file.
        if hasattr(parser, "parse_from_file"):
            parsed = parser.parse_from_file(str(onnx_path))
        else:  # pragma: no cover - very old TensorRT
            parsed = parser.parse(onnx_path.read_bytes())
        if not parsed:
            from inferno.models.export import describe_onnx

            errors = [str(parser.get_error(i)) for i in range(parser.num_errors)]
            raise RuntimeError(
                "TensorRT could not parse the ONNX graph:\n"
                + "\n".join(errors)
                + f"\n{describe_onnx(onnx_path)}"
                + f"\n[tensorrt {trt.__version__}]"
            )

        config = builder.create_builder_config()
        config.set_memory_pool_limit(
            trt.MemoryPoolType.WORKSPACE, cfg.trt_workspace_mb * 1024 * 1024
        )
        if strongly_typed:
            # Precision is fixed by the graph's own tensor types; the builder may not
            # override it, so the precision flags are not just unnecessary here - setting
            # one is an error. This is the stricter and more honest mode: the engine runs
            # exactly the precision the ONNX declares, which is the same graph ONNX
            # Runtime was given, so the two are genuinely comparable.
            pass
        elif cfg.precision is Precision.FP16:  # pragma: no cover - TensorRT 10 and older
            config.set_flag(trt.BuilderFlag.FP16)
        if not strongly_typed:
            # TF32 is ON by default in TensorRT. Strict FP32 means clearing it.
            if cfg.precision is Precision.TF32:
                config.set_flag(trt.BuilderFlag.TF32)
            else:
                config.clear_flag(trt.BuilderFlag.TF32)

        lo, opt, hi = profile
        shape = cfg.model.input_shape
        opt_profile = builder.create_optimization_profile()
        inp = network.get_input(0)
        self._input_name = inp.name
        opt_profile.set_shape(inp.name, (lo, *shape), (opt, *shape), (hi, *shape))
        config.add_optimization_profile(opt_profile)

        # Timing cache: tactic timings are expensive to rediscover on every build.
        cache_file = settings.engine_cache_dir / "timing.cache"
        try:
            existing = cache_file.read_bytes() if cache_file.exists() else b""
            timing_cache = config.create_timing_cache(existing)
            config.set_timing_cache(timing_cache, ignore_mismatch=False)
        except Exception:
            timing_cache = None

        plan = builder.build_serialized_network(network, config)
        if plan is None:
            raise RuntimeError(
                "TensorRT failed to build an engine (see the run log). Common causes: "
                "not enough VRAM for this batch size, or an unsupported op."
            )
        if timing_cache is not None:
            try:
                cache_file.parent.mkdir(parents=True, exist_ok=True)
                cache_file.write_bytes(memoryview(config.get_timing_cache().serialize()))
            except Exception:
                pass
        return bytes(plan)

    def prepare(self) -> PrepareInfo:
        import tensorrt as trt
        import torch

        from inferno.models.export import ensure_onnx

        cfg = self.cfg
        self._trt, self._torch = trt, torch
        t0 = time.perf_counter()

        profile = cfg.trt_profile or (cfg.batch_size, cfg.batch_size, cfg.batch_size)
        strongly_typed = self._wants_strong_typing(trt)
        # Where the precision comes from depends on the TensorRT generation:
        #
        #   TensorRT <= 10  "weakly typed": feed it the FP32 graph and set BuilderFlag.FP16,
        #                   after which the builder chooses per layer what to run in half
        #                   precision - fast, but what actually ran is the builder's call.
        #   TensorRT 11     those precision flags are gone. A network is built strongly
        #                   typed from a graph that already declares its own dtypes, so the
        #                   FP16 run means feeding it the FP16 ONNX.
        #
        # The second is better for a benchmark regardless of which TensorRT you have: ONNX
        # Runtime gets that exact same FP16 graph, so the two engines are running the same
        # arithmetic rather than each applying its own downcasting policy.
        graph_precision = Precision.FP16 if strongly_typed else Precision.FP32
        artifact = ensure_onnx(
            cfg.model, precision=graph_precision, batch_sizes=(profile[0], profile[2])
        )

        key = self._cache_key(artifact.sha256, profile)
        plan_path = settings.engine_cache_dir / f"{cfg.model.name}-{key}.plan"
        settings.engine_cache_dir.mkdir(parents=True, exist_ok=True)

        cache_hit = plan_path.exists()
        if cache_hit:
            plan = plan_path.read_bytes()
            build_ms = 0.0
        else:
            build_start = time.perf_counter()
            plan = self._build_plan(artifact.path, profile, strongly_typed)
            build_ms = (time.perf_counter() - build_start) * 1000
            plan_path.write_bytes(plan)

        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(plan)
        if engine is None:
            raise RuntimeError(f"could not deserialize {plan_path} (built for another GPU?)")
        context = engine.create_execution_context()

        # Allocate every I/O tensor once, on the device, at this batch size.
        self._tensors.clear()
        self._output_names.clear()
        for i in range(engine.num_io_tensors):
            tname = engine.get_tensor_name(i)
            is_input = engine.get_tensor_mode(tname) == trt.TensorIOMode.INPUT
            if is_input:
                self._input_name = tname
                context.set_input_shape(tname, (cfg.batch_size, *cfg.model.input_shape))
            else:
                self._output_names.append(tname)
        for tname in [self._input_name, *self._output_names]:
            shape = tuple(context.get_tensor_shape(tname))
            dtype = _np_to_torch_dtype(torch, trt.nptype(engine.get_tensor_dtype(tname)))
            buf = torch.empty(shape, dtype=dtype, device="cuda")
            self._tensors[tname] = buf
            context.set_tensor_address(tname, buf.data_ptr())

        self._engine, self._context = engine, context
        self._stream = torch.cuda.Stream()
        torch.cuda.synchronize()

        total_ms = (time.perf_counter() - t0) * 1000
        return PrepareInfo(
            build_time_ms=build_ms if not cache_hit else total_ms,
            artifact_path=str(plan_path),
            cache_hit=cache_hit,
            details={
                "profile_min_opt_max": list(profile),
                "strongly_typed": strongly_typed,
                "graph_precision": str(graph_precision),
                "engine_bytes": len(plan),
                "onnx": str(artifact.path),
                "load_ms": total_ms - build_ms,
                "tensorrt": trt.__version__,
            },
        )

    # -- run ---------------------------------------------------------------
    def set_input(self, batch: np.ndarray) -> None:
        torch = self._torch
        host = torch.from_numpy(np.ascontiguousarray(batch, dtype=np.float32))
        self._tensors[self._input_name].copy_(host.to(self._tensors[self._input_name].dtype))
        torch.cuda.synchronize()

    def infer(self) -> None:
        self._context.execute_async_v3(self._stream.cuda_stream)

    def sync(self) -> None:
        self._stream.synchronize()

    def fetch_outputs(self) -> np.ndarray:
        out = self._tensors[self._output_names[0]]
        return out.detach().float().cpu().numpy()

    def framework_memory_mb(self) -> float | None:
        eng = self._engine
        if eng is None:
            return None
        for attr in ("device_memory_size_v2", "device_memory_size"):
            try:
                size = getattr(eng, attr)
                if size:
                    return float(size) / 1024**2
            except Exception:
                continue
        return None

    def close(self) -> None:
        self._tensors.clear()
        self._context = None
        self._engine = None
        self._stream = None
