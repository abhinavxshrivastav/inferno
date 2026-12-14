"""Did the optimisation change the answer?

A speedup means nothing if the model now predicts something else. Full task accuracy
needs a labelled dataset per model, so the default metric here is *fidelity to the FP32
reference*, which works for any model with no labels at all:

    cosine similarity   - overall directional agreement of the output tensors
    max absolute error  - the worst single element (catches rare blow-ups the mean hides)
    top-1 agreement     - for classifiers: how often argmax still picks the same class

Task accuracy on a labelled subset comes in week 5, alongside INT8.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class Fidelity:
    cosine: float
    max_abs_err: float
    mean_abs_err: float
    top1_agreement: float | None

    def as_dict(self) -> dict[str, float | None]:
        return asdict(self)


def compare(reference: np.ndarray, actual: np.ndarray) -> Fidelity:
    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    act = np.asarray(actual, dtype=np.float64).reshape(-1)
    if ref.shape != act.shape:
        raise ValueError(f"output shape mismatch: reference {ref.shape} vs actual {act.shape}")

    denom = float(np.linalg.norm(ref) * np.linalg.norm(act))
    cosine = float(np.dot(ref, act) / denom) if denom > 0 else 0.0
    diff = np.abs(ref - act)

    top1 = None
    ref2d, act2d = np.asarray(reference), np.asarray(actual)
    if ref2d.ndim == 2 and ref2d.shape == act2d.shape and ref2d.shape[1] > 1:
        top1 = float((ref2d.argmax(axis=1) == act2d.argmax(axis=1)).mean())

    return Fidelity(
        cosine=cosine,
        max_abs_err=float(diff.max()),
        mean_abs_err=float(diff.mean()),
        top1_agreement=top1,
    )
