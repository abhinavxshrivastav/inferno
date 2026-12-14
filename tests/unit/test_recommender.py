from __future__ import annotations

import pytest

from inferno.core.config import Constraints
from inferno.recommend.pareto import Objective, dominates, pareto_front
from inferno.recommend.recommender import Candidate, candidate_from_metrics, recommend

OBJ = [Objective("latency_p99_ms", "min"), Objective("throughput_items_s", "max")]


def c(engine, precision, bs, p99, tput, mem=1000.0, cosine=1.0) -> Candidate:
    return Candidate(
        id=f"{engine}-{precision}-{bs}",
        engine=engine,
        precision=precision,
        batch_size=bs,
        latency_p50_ms=p99 * 0.8,
        latency_p99_ms=p99,
        throughput_items_s=tput,
        memory_mb=mem,
        cosine=cosine,
    )


def test_dominance_and_frontier():
    a = {"latency_p99_ms": 10, "throughput_items_s": 100}
    b = {"latency_p99_ms": 20, "throughput_items_s": 50}  # worse on both
    tradeoff = {"latency_p99_ms": 30, "throughput_items_s": 400}  # slower but far faster
    assert dominates(a, b, OBJ)
    assert not dominates(a, tradeoff, OBJ)
    assert pareto_front([a, b, tradeoff], OBJ) == [0, 2]


def test_points_missing_an_axis_are_not_on_the_frontier():
    assert pareto_front([{"latency_p99_ms": 1}], OBJ) == []


def test_picks_highest_throughput_and_explains_itself():
    cands = [
        c("pytorch", "fp32", 1, 20.0, 50),
        c("tensorrt", "fp16", 16, 40.0, 450),
        c("onnxruntime", "fp32", 8, 30.0, 210),
    ]
    rec = recommend(cands, Constraints(objective="throughput"))
    assert rec.chosen["label"] == "tensorrt/fp16/bs16"
    assert rec.feasible_count == 3
    joined = " ".join(rec.rationale)
    assert "9.00x throughput" in joined  # 450 / 50 against the PyTorch FP32 baseline
    assert rec.alternatives["lowest_latency"]["label"] == "pytorch/fp32/bs1"


def test_latency_slo_changes_the_answer_without_rerunning_anything():
    cands = [
        c("pytorch", "fp32", 1, 20.0, 50),
        c("tensorrt", "fp16", 16, 40.0, 450),
    ]
    rec = recommend(cands, Constraints(objective="throughput", max_p99_ms=25))
    assert rec.chosen["label"] == "pytorch/fp32/bs1"
    assert rec.rejected[0]["reason"].startswith("p99 40.00 ms > limit 25")


def test_accuracy_gate_rejects_a_fast_but_wrong_configuration():
    cands = [
        c("pytorch", "fp32", 1, 20.0, 50, cosine=1.0),
        c("tensorrt", "int8", 16, 5.0, 900, cosine=0.90),
    ]
    rec = recommend(cands, Constraints(objective="throughput", min_cosine=0.99))
    assert rec.chosen["label"] == "pytorch/fp32/bs1"
    assert "fidelity" in rec.rejected[0]["reason"]


def test_cost_objective_needs_a_price_and_falls_back_when_missing():
    cands = [c("a", "fp32", 1, 10.0, 100), c("b", "fp16", 8, 20.0, 400)]
    priced = recommend(cands, Constraints(objective="cost", gpu_hourly_usd=0.50))
    assert priced.objective == "cost"
    # $0.50/h over 400 items/s => 0.50 / (400*3600) * 1e6
    assert priced.chosen["cost_per_million_usd"] == pytest.approx(0.347, abs=0.01)

    unpriced = recommend(cands, Constraints(objective="cost"))
    assert unpriced.objective == "throughput"


def test_no_feasible_configuration_is_reported_not_guessed():
    rec = recommend([c("pytorch", "fp32", 1, 99.0, 10)], Constraints(max_p99_ms=1))
    assert rec.chosen is None
    assert rec.feasible_count == 0
    assert "None of the" in rec.rationale[0]


def test_candidate_from_metrics_maps_the_runner_payload():
    metrics = {
        "engine": "tensorrt",
        "precision": "fp16",
        "batch_size": 16,
        "latency": {"p50_ms": 3.0, "p99_ms": 4.0},
        "throughput_items_s": 500.0,
        "gpu_mem_delta_mb": 1800.0,
        "fidelity": {"cosine": 0.9999, "top1_agreement": 0.998},
        "build_time_ms": 61000.0,
        "warnings": ["throttling: power cap"],
    }
    cand = candidate_from_metrics("run-1", metrics)
    assert cand.label == "tensorrt/fp16/bs16"
    assert cand.memory_mb == 1800.0
    assert cand.top1_agreement == 0.998
    assert cand.warnings == ["throttling: power cap"]
