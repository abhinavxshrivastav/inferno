"""Process isolation: a broken run must cost one row, not the sweep."""

from __future__ import annotations

import pytest

from inferno.core.config import EngineName, ModelRef, Precision, RunConfig
from inferno.core.runner import make_input, run_isolated


def cfg(tmp_path, **kw) -> RunConfig:
    base = dict(
        model=ModelRef(name="resnet18", input_shape=(3, 224, 224), pretrained=False),
        engine=EngineName.PYTORCH,
        precision=Precision.FP32,
        batch_size=1,
        device="cpu",
        warmup_iters=1,
        warmup_seconds=0,
        iters=2,
        repeats=1,
        throughput_iters=2,
        workdir=tmp_path,
    )
    base.update(kw)
    return RunConfig(**base)


def test_input_is_identical_for_every_engine_at_a_given_seed():
    a = make_input(cfg(__import__("pathlib").Path("."), engine=EngineName.PYTORCH))
    b = make_input(cfg(__import__("pathlib").Path("."), engine=EngineName.TENSORRT))
    assert (a == b).all()  # same bytes, or the comparison is not a comparison


@pytest.mark.slow
def test_failure_inside_a_run_is_reported_not_raised(tmp_path, isolated_settings):
    result = run_isolated(cfg(tmp_path, model=ModelRef(name="not_a_real_model", pretrained=False)))
    assert result.status == "failed"
    assert "not_a_real_model" in (result.error or "")
    assert result.metrics is None
    # The child's traceback is kept for the dashboard instead of being swallowed.
    assert "Traceback" in (result.log_tail or "")


@pytest.mark.slow
def test_timeout_kills_the_child_and_records_it(tmp_path, isolated_settings):
    result = run_isolated(cfg(tmp_path, timeout_s=0.5))
    assert result.status == "failed"
    assert "timed out" in (result.error or "")


@pytest.mark.slow
def test_each_run_writes_its_own_log(tmp_path, isolated_settings):
    config = cfg(tmp_path)
    run_isolated(config)
    assert (tmp_path / config.run_id / "run.log").exists()
