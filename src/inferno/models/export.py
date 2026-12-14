"""PyTorch -> ONNX export, FP16 conversion, and ONNX input inspection.

Exporting is where most of the "my TensorRT number is wrong" bugs are born, so every
export here is (a) cached by content, (b) checked with `onnx.checker`, and (c) verified
numerically against the PyTorch model it came from. An export that does not reproduce
PyTorch's outputs is not a faster model, it is a different model.
"""

from __future__ import annotations

import contextlib
import io
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from inferno.core.config import ModelRef, Precision
from inferno.models.artifacts import key_from, sha256_file
from inferno.settings import settings

DEFAULT_OPSET = 17
# An export whose outputs drift more than this from PyTorch is broken, not "different".
PARITY_TOLERANCE = 1e-2


@dataclass(frozen=True)
class OnnxArtifact:
    path: Path
    sha256: str
    input_name: str
    cache_hit: bool
    details: dict = field(default_factory=dict)


def onnx_input_spec(path: Path) -> tuple[str, tuple[int, ...], str]:
    """(input_name, shape_without_batch, dtype) for an uploaded ONNX file."""
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    initializers = {i.name for i in model.graph.initializer}
    graph_inputs = [i for i in model.graph.input if i.name not in initializers]
    if not graph_inputs:
        raise ValueError("the ONNX graph has no free inputs")
    if len(graph_inputs) > 1:
        raise ValueError(
            f"Inferno v1 supports single-input models; this graph has "
            f"{len(graph_inputs)}: {[i.name for i in graph_inputs]}"
        )
    inp = graph_inputs[0]
    dims = inp.type.tensor_type.shape.dim
    shape: list[int] = []
    for pos, d in enumerate(dims):
        if pos == 0:
            continue  # batch dimension, static or dynamic - we drive it ourselves
        if d.HasField("dim_value") and d.dim_value > 0:
            shape.append(int(d.dim_value))
        else:
            raise ValueError(
                f"input '{inp.name}' has a dynamic dimension at position {pos}; "
                "Inferno needs every non-batch dimension to be fixed"
            )
    elem_type = inp.type.tensor_type.elem_type
    dtype = "float32" if elem_type == onnx.TensorProto.FLOAT else str(elem_type)
    return inp.name, tuple(shape), dtype


def inline_external_data(path: Path) -> dict:
    """Fold a split export back into a single self-contained .onnx file.

    PyTorch's dynamo exporter writes the graph and the weights separately: a small .onnx
    next to a large `.onnx.data`. That is the right default for multi-gigabyte models, and
    wrong for everything Inferno does with the file afterwards:

    * **Portability.** A model registered through the API, downloaded by a worker on
      another machine, or copied into a cache is one file. The weights file does not
      travel with it, and the model silently becomes unloadable.
    * **Identity.** Artifacts are cached by the SHA-256 of the .onnx, and the TensorRT
      engine cache keys on that hash. With the weights outside, the hash describes the
      *architecture* only - two models with identical structure and different weights
      could share a cache entry, and a run would benchmark the wrong network.
    * **Parsers.** A reader given only the bytes has no directory in which to find the
      weights, and fails on the first external tensor.

    Models above the 2 GB protobuf limit cannot be inlined; those keep external data, and
    every reader here is path-aware so they still work.
    """
    import onnx
    from onnx.external_data_helper import convert_model_from_external_data

    model = onnx.load(str(path), load_external_data=False)
    sidecars = {
        entry.value
        for init in model.graph.initializer
        if init.data_location == onnx.TensorProto.EXTERNAL
        for entry in init.external_data
        if entry.key == "location"
    }
    if not sidecars:
        return {"external_data": False}

    model = onnx.load(str(path))  # now with the weights resolved from the sidecar
    convert_model_from_external_data(model)  # clears the flags so the save writes inline
    try:
        onnx.save_model(model, str(path))
    except Exception as exc:  # over the protobuf limit: keep the split layout
        return {"external_data": True, "inlined": False, "reason": str(exc)[:160]}

    for name in sidecars:
        (path.parent / name).unlink(missing_ok=True)
    return {"external_data": True, "inlined": True, "sidecars": sorted(sidecars)}


def describe_onnx(path: Path) -> str:
    """A one-line description of a graph, for when a runtime refuses to load it.

    A parser error like "failed to import initializer fc.bias" is almost never about that
    tensor: it is about how the file stores weights (external data it cannot find, a dtype
    it does not support, an IR version it does not know). Printing those facts next to the
    error turns a web search into a diagnosis.
    """
    try:
        import onnx

        model = onnx.load(str(path), load_external_data=False)
        inits = model.graph.initializer
        external = [i.name for i in inits if i.data_location == onnx.TensorProto.EXTERNAL]
        empty = [
            i.name
            for i in inits
            if i.data_location != onnx.TensorProto.EXTERNAL
            and not i.raw_data
            and not (i.float_data or i.int32_data or i.int64_data or i.double_data)
        ]
        return (
            f"[graph: ir_version={model.ir_version} "
            f"opset={[o.version for o in model.opset_import]} "
            f"producer={model.producer_name} {model.producer_version} "
            f"initializers={len(inits)} dtypes={sorted({i.data_type for i in inits})} "
            f"external={len(external)}{external[:3]} empty={len(empty)}{empty[:3]} "
            f"size={path.stat().st_size / 1024**2:.1f} MB]"
        )
    except Exception as exc:  # the diagnostic must never replace the original error
        return f"[could not inspect {path}: {type(exc).__name__}: {exc}]"


def _export_from_torch(ref: ModelRef, out_path: Path, opset: int) -> dict:
    import torch

    from inferno.models.zoo import load_torch_model

    model = load_torch_model(ref.name, pretrained=ref.pretrained).eval()
    dummy = torch.randn(1, *ref.input_shape)
    kwargs = dict(
        input_names=["input"],
        output_names=["output"],
        dynamic_axes={"input": {0: "batch"}, "output": {0: "batch"}},
        opset_version=opset,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    exporter = "dynamo"
    chatter = io.StringIO()
    try:
        # The dynamo exporter (torch.export based) is the default from PyTorch 2.9 and
        # traces symbolically instead of recording one concrete run. It needs onnxscript.
        #
        # Its progress output contains emoji, which a non-UTF-8 console (Windows cp1252)
        # cannot encode - the exporter then dies with a UnicodeEncodeError and we would
        # quietly fall back to the other exporter. That is far worse than it sounds: the
        # same code would produce a *different graph* on Windows than on Linux, so a
        # benchmark run on one machine would not be comparable to the other. Capturing its
        # output keeps the choice of exporter a decision, not an accident of the terminal.
        with contextlib.redirect_stdout(chatter), contextlib.redirect_stderr(chatter):
            torch.onnx.export(model, (dummy,), str(out_path), dynamo=True, **kwargs)
    except Exception as exc:
        # Fall back to the legacy TorchScript tracer: deprecated, but it still handles
        # models the dynamo path rejects. Tracing freezes data-dependent control flow, so
        # the exporter used is recorded with the artifact.
        exporter = f"torchscript (dynamo failed: {type(exc).__name__}: {str(exc)[:120]})"
        with contextlib.redirect_stdout(chatter), contextlib.redirect_stderr(chatter):
            torch.onnx.export(model, (dummy,), str(out_path), dynamo=False, **kwargs)
    export_ms = (time.perf_counter() - t0) * 1000

    import onnx

    # Before anything else reads it: make the file stand on its own (see inline_external_data).
    packaging = inline_external_data(out_path)
    onnx.checker.check_model(str(out_path))

    details = {"exporter": exporter, "export_ms": export_ms, "opset": opset, **packaging}
    details.update(_parity_check(model, out_path, ref))
    return details


def _parity_check(torch_model, onnx_path: Path, ref: ModelRef) -> dict:
    """Does the exported graph still compute what PyTorch computed?"""
    try:
        import onnxruntime as ort
        import torch
    except Exception as exc:  # pragma: no cover - parity is best effort
        return {"parity": None, "parity_error": str(exc)}

    rng = np.random.default_rng(0)
    sample = rng.standard_normal((2, *ref.input_shape), dtype=np.float32)
    with torch.inference_mode():
        expected = torch_model(torch.from_numpy(sample)).detach().float().cpu().numpy()

    so = ort.SessionOptions()
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx_path), so, providers=["CPUExecutionProvider"])
    actual = sess.run(None, {sess.get_inputs()[0].name: sample})[0]

    max_abs_err = float(np.abs(expected - actual).max())
    if max_abs_err > PARITY_TOLERANCE:
        raise RuntimeError(
            f"ONNX export of {ref.name} does not match PyTorch "
            f"(max abs error {max_abs_err:.4g} > {PARITY_TOLERANCE}); refusing to benchmark it"
        )
    return {"parity_max_abs_err": max_abs_err}


def _base_onnx(ref: ModelRef, opset: int) -> OnnxArtifact:
    if ref.source == "onnx":
        if ref.path is None or not Path(ref.path).exists():
            raise FileNotFoundError(f"ONNX model file not found: {ref.path}")
        path = Path(ref.path)
        input_name, _, _ = onnx_input_spec(path)
        return OnnxArtifact(path, sha256_file(path), input_name, cache_hit=True, details={})

    import torch

    key = key_from(
        ref.name, ref.pretrained, ref.input_shape, opset, torch.__version__, "fp32"
    )
    settings.onnx_cache_dir.mkdir(parents=True, exist_ok=True)
    path = settings.onnx_cache_dir / f"{ref.name}-{key}.onnx"
    meta_path = path.with_suffix(".meta.json")

    if path.exists():
        details = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        return OnnxArtifact(path, sha256_file(path), "input", cache_hit=True, details=details)

    details = _export_from_torch(ref, path, opset)
    meta_path.write_text(json.dumps(details, indent=2, default=str))
    return OnnxArtifact(path, sha256_file(path), "input", cache_hit=False, details=details)


def _to_fp16(base: OnnxArtifact) -> OnnxArtifact:
    """Convert the graph to FP16, keeping FP32 inputs/outputs.

    `keep_io_types=True` inserts Cast nodes at the boundary so the session still takes and
    returns float32. That keeps the comparison honest: every engine is fed the exact same
    float32 batch, and only the internal compute precision differs.
    """
    import onnx

    try:
        from onnxconverter_common import float16
    except Exception as exc:
        raise RuntimeError(
            "FP16 conversion needs onnxconverter-common (`uv sync --extra gpu`)"
        ) from exc

    out_path = base.path.with_name(f"{base.path.stem}-fp16{base.path.suffix}")
    if out_path.exists():
        return OnnxArtifact(
            out_path, sha256_file(out_path), base.input_name, cache_hit=True, details=base.details
        )

    t0 = time.perf_counter()
    model16 = float16.convert_float_to_float16(
        onnx.load(str(base.path)), keep_io_types=True, disable_shape_infer=False
    )
    onnx.save(model16, str(out_path))
    details = dict(base.details)
    details["fp16_convert_ms"] = (time.perf_counter() - t0) * 1000
    return OnnxArtifact(out_path, sha256_file(out_path), base.input_name, False, details)


def ensure_onnx(
    ref: ModelRef,
    precision: Precision = Precision.FP32,
    batch_sizes: tuple[int, ...] = (1,),
    opset: int = DEFAULT_OPSET,
) -> OnnxArtifact:
    """Return the ONNX graph to feed to a runtime, exporting/converting if needed.

    `batch_sizes` is informational: the exported graph always has a dynamic batch
    dimension, so one file serves the whole sweep.
    """
    base = _base_onnx(ref, opset)
    if precision is Precision.FP16:
        return _to_fp16(base)
    return base
