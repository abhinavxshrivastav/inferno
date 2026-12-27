"""The real measurement path, exercised on the CPU.

CI has no GPU, so the CPU execution provider is what keeps these code paths honest: the
export, the reference pass, the harness, the fidelity check and the subprocess plumbing
are all the same objects the CUDA path uses. Only the device differs.
"""

from __future__ import annotations

import pytest

from inferno.core.config import BenchmarkSpec, EngineName, Precision
from inferno.core.runner import ensure_reference, run_isolated
from inferno.core.sweep import run_sweep
from inferno.models.zoo import model_ref

pytestmark = pytest.mark.slow


def tiny_spec(**kw) -> BenchmarkSpec:
    base = dict(
        model=model_ref("resnet18", pretrained=False),
        engines=[EngineName.PYTORCH, EngineName.ONNXRUNTIME],
        precisions=[Precision.FP32],
        batch_sizes=[1],
        device="cpu",
        warmup_iters=1,
        warmup_seconds=0.0,
        iters=3,
        repeats=1,
        throughput_iters=2,
    )
    base.update(kw)
    return BenchmarkSpec(**base)


def test_onnx_export_matches_pytorch_and_both_engines_agree(tmp_path, isolated_settings):
    spec = tiny_spec()
    sweep = run_sweep(spec, workdir=tmp_path, collect_env=False)

    assert len(sweep.results) == 2
    for result in sweep.results:
        assert result.status == "succeeded", result.error
        m = result.metrics
        assert m["latency"]["p50_ms"] > 0
        assert m["throughput_items_s"] > 0
        assert m["latency"]["count"] == 3
        # Same weights, same input, same maths - a different answer here means the
        # export or the engine is wrong, and no speed number would be worth having.
        assert m["fidelity"]["cosine"] == pytest.approx(1.0, abs=1e-4)
        assert m["fidelity"]["top1_agreement"] == 1.0

    assert sweep.recommendation is not None
    assert sweep.recommendation.chosen is not None


def test_export_is_one_self_contained_file(isolated_settings):
    """No external weights file.

    PyTorch's dynamo exporter splits weights into a sibling `.onnx.data` by default. That
    broke TensorRT on a real run (it is handed bytes, not a directory, so it cannot find
    them), and it silently breaks every path that moves the model as a single file: API
    upload, worker download, artifact cache identity.
    """
    import onnx

    from inferno.models.export import ensure_onnx

    artifact = ensure_onnx(model_ref("resnet18", pretrained=False))
    model = onnx.load(str(artifact.path), load_external_data=False)
    external = [
        i.name
        for i in model.graph.initializer
        if i.data_location == onnx.TensorProto.EXTERNAL
    ]
    assert external == [], f"weights left outside the file: {external[:5]}"
    assert list(artifact.path.parent.glob("*.onnx.data")) == []


def test_fp16_graph_is_the_one_both_gpu_engines_can_consume(isolated_settings):
    """The FP16 export is the single input to two different GPU paths.

    ONNX Runtime runs it directly, and since TensorRT 11 removed the FP16 builder flag,
    TensorRT builds a *strongly typed* network from this same graph - precision comes from
    the file, not from a builder hint. That makes these properties load-bearing, and they
    are checkable on a CPU even though neither GPU path is:

    * weights really are FP16, or nothing was converted;
    * inputs and outputs stay FP32 (`keep_io_types`), so every engine is handed the
      identical float32 batch and only the internal compute precision differs;
    * no external weights file, which is what broke the TensorRT parser once already.
    """
    import onnx

    from inferno.core.config import Precision
    from inferno.models.export import ensure_onnx

    ref = model_ref("resnet18", pretrained=False)
    fp32 = ensure_onnx(ref, precision=Precision.FP32)
    fp16 = ensure_onnx(ref, precision=Precision.FP16)
    onnx.checker.check_model(str(fp16.path))

    model = onnx.load(str(fp16.path), load_external_data=False)
    initializers = model.graph.initializer
    assert [i.name for i in initializers if i.data_location == onnx.TensorProto.EXTERNAL] == []
    assert onnx.TensorProto.FLOAT16 in {i.data_type for i in initializers}

    free_inputs = {i.name for i in initializers}
    boundary = [t for t in (*model.graph.input, *model.graph.output) if t.name not in free_inputs]
    assert boundary, "graph has no free inputs or outputs"
    for tensor in boundary:
        assert tensor.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, (
            f"{tensor.name} is not FP32; engines would receive different inputs"
        )

    # Half-precision weights: the file should be far smaller, not marginally so.
    assert fp16.path.stat().st_size < fp32.path.stat().st_size * 0.75


def test_reference_pass_writes_outputs_once_and_is_reused(tmp_path, isolated_settings):
    ref = model_ref("resnet18", pretrained=False)
    first = ensure_reference(ref, batch_size=1, device="cpu", workdir=tmp_path)
    assert first is not None and first.exists()
    mtime = first.stat().st_mtime
    again = ensure_reference(ref, batch_size=1, device="cpu", workdir=tmp_path)
    assert again == first and again.stat().st_mtime == mtime


def test_throughput_phase_is_at_least_as_fast_as_serial_latency(tmp_path, isolated_settings):
    spec = tiny_spec(engines=[EngineName.ONNXRUNTIME], throughput_iters=5, iters=5)
    sweep = run_sweep(spec, workdir=tmp_path, collect_env=False)
    m = sweep.results[0].metrics
    # Pipelining can only help; if this ever inverts, the two phases are not measuring
    # what their names claim.
    assert m["throughput_per_iter_ms"] <= m["latency"]["p99_ms"] * 1.5


def test_unavailable_engine_fails_the_run_with_a_readable_reason(tmp_path, isolated_settings):
    from inferno.core.matrix import build_run_config

    cfg = build_run_config(
        tiny_spec(device="cpu"), "tensorrt", "fp32", 1, workdir=tmp_path
    )
    result = run_isolated(cfg)
    assert result.status == "failed"
    assert "tensorrt" in (result.error or "").lower() or "TensorRT" in (result.error or "")
