from __future__ import annotations

from inferno.core.config import BenchmarkSpec, EngineName, ModelRef, Precision, TrtProfileMode
from inferno.core.matrix import expand


def spec(**kw) -> BenchmarkSpec:
    base = dict(
        model=ModelRef(name="resnet18", input_shape=(3, 224, 224)),
        engines=[EngineName.PYTORCH, EngineName.ONNXRUNTIME, EngineName.TENSORRT],
        precisions=[Precision.FP32, Precision.FP16],
        batch_sizes=[1, 8],
    )
    base.update(kw)
    return BenchmarkSpec(**base)


def test_full_matrix_on_cuda():
    runs, skipped = expand(spec())
    assert len(runs) == 3 * 2 * 2
    assert skipped == []


def test_cpu_device_skips_gpu_only_combinations_with_reasons():
    runs, skipped = expand(spec(device="cpu"))
    # Only PyTorch and ORT at strict FP32 survive on a CPU.
    assert {(r.engine, r.precision) for r in runs} == {
        (EngineName.PYTORCH, Precision.FP32),
        (EngineName.ONNXRUNTIME, Precision.FP32),
    }
    reasons = {s.reason for s in skipped}
    assert any("TensorRT" in r or "tensorrt" in r for r in reasons)
    assert any("fp16" in r for r in reasons)
    # Nothing is dropped silently: every cell is either a run or an explained skip.
    assert len(runs) + len(skipped) == 3 * 2 * 2


def test_uploaded_onnx_cannot_run_in_eager_pytorch():
    model = ModelRef(name="up", source="onnx", path="/tmp/x.onnx", input_shape=(3, 224, 224))
    runs, skipped = expand(spec(model=model))
    assert all(r.engine is not EngineName.PYTORCH for r in runs)
    assert any("no PyTorch graph" in s.reason for s in skipped)


def test_trt_profile_per_batch_vs_shared():
    runs, _ = expand(spec(batch_sizes=[1, 8, 16], trt_profile_mode=TrtProfileMode.PER_BATCH))
    trt = [r for r in runs if r.engine is EngineName.TENSORRT]
    assert all(r.trt_profile == (r.batch_size,) * 3 for r in trt)

    runs, _ = expand(spec(batch_sizes=[1, 8, 16], trt_profile_mode=TrtProfileMode.SHARED))
    trt = [r for r in runs if r.engine is EngineName.TENSORRT]
    assert all(r.trt_profile == (1, 8, 16) for r in trt)


def test_shuffle_is_deterministic_but_interleaves_engines():
    a, _ = expand(spec())
    b, _ = expand(spec())
    assert [r.label for r in a] == [r.label for r in b]  # reproducible

    ordered, _ = expand(spec(shuffle=False))
    assert [r.label for r in ordered] != [r.label for r in a]
