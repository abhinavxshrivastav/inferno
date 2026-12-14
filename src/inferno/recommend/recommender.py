"""Constraints -> feasible set -> Pareto frontier -> a ranked answer with reasons.

Deliberately rule-based, not learned. A recommendation a user cannot audit is worthless
in an infrastructure tool: every answer here comes with the numbers behind it, the
baseline it was compared to, and the list of what was rejected and why.

The cost model is the part people actually act on:

    USD per 1M inferences = hourly GPU price / (items per second * 3600) * 1e6

which is how a 2x throughput win turns into a halved serving bill.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

from inferno.core.config import Constraints
from inferno.recommend.pareto import Objective, pareto_front

PARETO_OBJECTIVES = [
    Objective("latency_p99_ms", "min"),
    Objective("throughput_items_s", "max"),
    Objective("memory_mb", "min"),
]


@dataclass
class Candidate:
    id: str | None
    engine: str
    precision: str
    batch_size: int
    latency_p50_ms: float | None = None
    latency_p99_ms: float | None = None
    throughput_items_s: float | None = None
    memory_mb: float | None = None
    cosine: float | None = None
    top1_agreement: float | None = None
    energy_per_item_mj: float | None = None
    build_time_ms: float | None = None
    cost_per_million_usd: float | None = None
    warnings: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.engine}/{self.precision}/bs{self.batch_size}"

    def as_dict(self) -> dict:
        d = asdict(self)
        d["label"] = self.label
        return d


@dataclass
class Recommendation:
    chosen: dict | None
    objective: str
    rationale: list[str]
    alternatives: dict[str, dict | None]
    pareto: list[dict]
    rejected: list[dict]
    feasible_count: int
    considered_count: int

    def as_dict(self) -> dict:
        return asdict(self)


def candidate_from_metrics(run_id: str | None, metrics: dict[str, Any]) -> Candidate:
    """Flatten one run's metrics blob into something comparable."""
    latency = metrics.get("latency") or {}
    fidelity = metrics.get("fidelity") or {}
    memory = (
        metrics.get("gpu_mem_delta_mb")
        or metrics.get("gpu_mem_peak_mb")
        or metrics.get("gpu_mem_framework_mb")
    )
    return Candidate(
        id=run_id,
        engine=str(metrics.get("engine")),
        precision=str(metrics.get("precision")),
        batch_size=int(metrics.get("batch_size", 1)),
        latency_p50_ms=latency.get("p50_ms"),
        latency_p99_ms=latency.get("p99_ms"),
        throughput_items_s=metrics.get("throughput_items_s"),
        memory_mb=memory,
        cosine=fidelity.get("cosine"),
        top1_agreement=fidelity.get("top1_agreement"),
        energy_per_item_mj=metrics.get("energy_per_item_mj"),
        build_time_ms=metrics.get("build_time_ms"),
        warnings=list(metrics.get("warnings") or []),
    )


def _apply_cost(cands: list[Candidate], hourly_usd: float | None) -> None:
    if not hourly_usd:
        return
    for c in cands:
        if c.throughput_items_s:
            c.cost_per_million_usd = hourly_usd / (c.throughput_items_s * 3600) * 1e6


def _reject_reason(c: Candidate, k: Constraints) -> str | None:
    if k.max_p99_ms is not None:
        if c.latency_p99_ms is None:
            return "no p99 latency recorded"
        if c.latency_p99_ms > k.max_p99_ms:
            return f"p99 {c.latency_p99_ms:.2f} ms > limit {k.max_p99_ms:g} ms"
    if k.max_memory_mb is not None:
        if c.memory_mb is None:
            return "no memory measurement available"
        if c.memory_mb > k.max_memory_mb:
            return f"{c.memory_mb:.0f} MB > limit {k.max_memory_mb:g} MB"
    if k.min_cosine is not None and c.cosine is not None and c.cosine < k.min_cosine:
        return f"output fidelity {c.cosine:.5f} < required cosine {k.min_cosine}"
    if (
        k.min_top1_agreement is not None
        and c.top1_agreement is not None
        and c.top1_agreement < k.min_top1_agreement
    ):
        return f"top-1 agreement {c.top1_agreement:.3f} < required {k.min_top1_agreement}"
    return None


_SORT_KEYS = {
    "throughput": lambda c: (-(c.throughput_items_s or 0), c.latency_p99_ms or float("inf")),
    "latency": lambda c: (c.latency_p99_ms or float("inf"), -(c.throughput_items_s or 0)),
    "memory": lambda c: (c.memory_mb or float("inf"), -(c.throughput_items_s or 0)),
    "cost": lambda c: (c.cost_per_million_usd or float("inf"), -(c.throughput_items_s or 0)),
}


def _baseline(cands: list[Candidate], target: Candidate) -> Candidate | None:
    """The 'do nothing' configuration: PyTorch FP32, ideally at the same batch size."""
    fp32 = [c for c in cands if c.engine == "pytorch" and c.precision == "fp32"]
    if not fp32:
        fp32 = [c for c in cands if c.precision == "fp32"]
    if not fp32:
        return None
    same = [c for c in fp32 if c.batch_size == target.batch_size]
    return (same or sorted(fp32, key=lambda c: c.batch_size))[0]


def recommend(
    candidates: list[Candidate], constraints: Constraints | None = None
) -> Recommendation:
    k = constraints or Constraints()
    _apply_cost(candidates, k.gpu_hourly_usd)

    feasible: list[Candidate] = []
    rejected: list[dict] = []
    for c in candidates:
        reason = _reject_reason(c, k)
        if reason:
            rejected.append({"label": c.label, "id": c.id, "reason": reason})
        else:
            feasible.append(c)

    objective = k.objective
    if objective == "cost" and not k.gpu_hourly_usd:
        objective = "throughput"

    points = [c.as_dict() for c in feasible]
    # Only compare on axes every candidate actually has. GPU memory is unavailable on a
    # CPU run (and wherever NVML is blocked), and a missing axis would otherwise empty
    # the frontier instead of narrowing it.
    axes = [o for o in PARETO_OBJECTIVES if all(p.get(o.key) is not None for p in points)]
    pareto_idx = pareto_front(points, axes) if len(axes) >= 2 else []
    pareto = [points[i] for i in pareto_idx]

    rationale: list[str] = []
    if not feasible:
        rationale.append(
            f"None of the {len(candidates)} measured configurations met the constraints."
        )
        if rejected:
            rationale.append("Closest rejections: " + "; ".join(r["reason"] for r in rejected[:3]))
        return Recommendation(
            chosen=None,
            objective=objective,
            rationale=rationale,
            alternatives={"lowest_latency": None, "lowest_memory": None, "cheapest": None},
            pareto=[],
            rejected=rejected,
            feasible_count=0,
            considered_count=len(candidates),
        )

    # Prefer a frontier point; ranking only decides *which* trade-off to take.
    pool = [feasible[i] for i in pareto_idx] or feasible
    chosen = sorted(pool, key=_SORT_KEYS[objective])[0]

    if axes:
        axis_names = ", ".join(f"{o.direction} {o.key}" for o in axes)
        rationale.append(
            f"{len(feasible)} of {len(candidates)} configurations met the constraints; "
            f"{len(pareto)} are on the Pareto frontier ({axis_names})."
        )
    else:
        rationale.append(
            f"{len(feasible)} of {len(candidates)} configurations met the constraints. "
            "Too few comparable metrics for a Pareto frontier."
        )
    verb = {
        "throughput": "highest throughput",
        "latency": "lowest p99 latency",
        "memory": "smallest GPU memory footprint",
        "cost": "lowest cost per million inferences",
    }[objective]
    detail = []
    if chosen.throughput_items_s:
        detail.append(f"{chosen.throughput_items_s:,.0f} items/s")
    if chosen.latency_p99_ms:
        detail.append(f"p99 {chosen.latency_p99_ms:.2f} ms")
    if chosen.memory_mb:
        detail.append(f"{chosen.memory_mb:.0f} MB")
    if chosen.cost_per_million_usd:
        detail.append(f"${chosen.cost_per_million_usd:.2f}/1M")
    rationale.append(f"Chose {chosen.label} - {verb} among them ({', '.join(detail)}).")

    base = _baseline(candidates, chosen)
    if base and base.label != chosen.label:
        bits = []
        if base.throughput_items_s and chosen.throughput_items_s:
            bits.append(f"{chosen.throughput_items_s / base.throughput_items_s:.2f}x throughput")
        if base.latency_p99_ms and chosen.latency_p99_ms:
            bits.append(f"{base.latency_p99_ms / chosen.latency_p99_ms:.2f}x lower p99")
        if base.memory_mb and chosen.memory_mb:
            bits.append(f"{base.memory_mb / chosen.memory_mb:.2f}x less GPU memory")
        if bits:
            rationale.append(f"Versus the {base.label} baseline: " + ", ".join(bits) + ".")
    if chosen.cosine is not None:
        rationale.append(
            f"Output fidelity vs FP32: cosine {chosen.cosine:.5f}"
            + (
                f", top-1 agreement {chosen.top1_agreement:.1%}."
                if chosen.top1_agreement is not None
                else "."
            )
        )
    if chosen.build_time_ms:
        rationale.append(
            f"One-off build/load cost for this configuration: {chosen.build_time_ms / 1000:.1f}s."
        )
    if chosen.warnings:
        rationale.append("Caution: " + "; ".join(chosen.warnings))
    if rejected:
        rationale.append(f"{len(rejected)} configuration(s) were rejected by the constraints.")

    alt = {
        "lowest_latency": sorted(feasible, key=_SORT_KEYS["latency"])[0].as_dict(),
        "lowest_memory": sorted(feasible, key=_SORT_KEYS["memory"])[0].as_dict(),
        "cheapest": (
            sorted(feasible, key=_SORT_KEYS["cost"])[0].as_dict() if k.gpu_hourly_usd else None
        ),
    }
    return Recommendation(
        chosen=chosen.as_dict(),
        objective=objective,
        rationale=rationale,
        alternatives=alt,
        pareto=pareto,
        rejected=rejected,
        feasible_count=len(feasible),
        considered_count=len(candidates),
    )
