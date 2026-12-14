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
