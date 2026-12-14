"""Pareto frontier.

There is no single "best" configuration, because the objectives fight each other: a
bigger batch raises throughput but also raises per-request latency and memory. A
configuration is *dominated* when some other configuration is at least as good on every
objective and strictly better on one - those can be discarded without knowing the user's
preferences. What remains is the frontier: the only configurations worth arguing about.

O(n^2) dominance testing is used deliberately: n is the size of a sweep (tens, not
millions), and the naive version is obviously correct. The O(n log n) sweep-line
alternative only pays off in two dimensions.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Objective:
    key: str
    direction: Literal["min", "max"]

    def better(self, a: float, b: float) -> bool:
        return a < b if self.direction == "min" else a > b


def _values(point: dict, objectives: Sequence[Objective]) -> list[float] | None:
    out = []
    for obj in objectives:
        v = point.get(obj.key)
        if v is None:
            return None  # a point we cannot compare on every axis is not on the frontier
        out.append(float(v))
    return out


def dominates(a: dict, b: dict, objectives: Sequence[Objective]) -> bool:
    """True if `a` is at least as good as `b` everywhere and strictly better somewhere."""
    va, vb = _values(a, objectives), _values(b, objectives)
    if va is None or vb is None:
        return False
    strictly_better = False
    for obj, x, y in zip(objectives, va, vb, strict=True):
        if obj.better(y, x):
            return False
        if obj.better(x, y):
            strictly_better = True
    return strictly_better


def pareto_front(points: Sequence[dict], objectives: Sequence[Objective]) -> list[int]:
    """Indices of the non-dominated points, input order preserved."""
    front: list[int] = []
    for i, p in enumerate(points):
        if _values(p, objectives) is None:
            continue
        if not any(dominates(q, p, objectives) for j, q in enumerate(points) if j != i):
            front.append(i)
    return front
