from __future__ import annotations

import numpy as np
import pytest

from inferno.core.fidelity import compare
from inferno.core.stats import series_summary, summarize


def test_percentiles_and_noise_indicator():
    samples = list(range(1, 101))  # 1..100 ms
    s = summarize(samples)
    assert s.count == 100
    assert s.p50_ms == pytest.approx(50.5)
    assert s.p99_ms == pytest.approx(99.01, abs=0.1)
    assert s.min_ms == 1 and s.max_ms == 100
    assert s.cv == pytest.approx(s.std_ms / s.mean_ms)


def test_mean_hides_the_tail_that_percentiles_expose():
    # 5 stalls in 100 iterations: the mean still looks acceptable, p99 does not.
    samples = [10.0] * 95 + [500.0] * 5
    s = summarize(samples)
    assert s.mean_ms < 40  # "average latency is fine"
    assert s.p99_ms > 400  # one request in twenty is 50x slower
    assert s.cv > 0.5  # and the run is flagged as noisy


def test_a_single_outlier_is_below_the_p99_of_100_samples():
    # Interpolated p99 over 100 points sits between the 99th and 100th value, so one
    # stall barely registers. This is why the harness collects >=200 samples per repeat:
    # a tail statistic needs enough samples to have a tail.
    s = summarize([10.0] * 99 + [500.0])
    assert s.p99_ms < 20
    assert s.max_ms == 500.0


def test_summarize_rejects_empty():
    with pytest.raises(ValueError):
        summarize([])


def test_series_summary_ignores_unsupported_samples():
    assert series_summary([None, None]) is None
    out = series_summary([1.0, None, 3.0])
    assert out == {"mean": 2.0, "max": 3.0, "min": 1.0}


def test_fidelity_identical_outputs():
    ref = np.random.default_rng(0).standard_normal((4, 10)).astype(np.float32)
    f = compare(ref, ref)
    assert f.cosine == pytest.approx(1.0)
    assert f.max_abs_err == 0.0
    assert f.top1_agreement == 1.0


def test_fidelity_detects_fp16_style_drift_and_class_flips():
    rng = np.random.default_rng(1)
    ref = rng.standard_normal((8, 5)).astype(np.float32)
    noisy = ref + rng.standard_normal(ref.shape).astype(np.float32) * 1e-3
    f = compare(ref, noisy)
    assert f.cosine > 0.999  # tiny drift: still the same model
    assert 0.0 < f.max_abs_err < 0.01

    flipped = ref.copy()
    flipped[0] = flipped[0][::-1]
    assert compare(ref, flipped).top1_agreement < 1.0


def test_fidelity_shape_mismatch_is_an_error():
    with pytest.raises(ValueError):
        compare(np.zeros((2, 3)), np.zeros((2, 4)))
