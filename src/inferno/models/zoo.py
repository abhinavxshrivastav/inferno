"""A small curated model zoo.

Curated, not arbitrary, for two reasons:

* **Security.** Accepting uploaded `.pt` files would mean calling `torch.load` on
  attacker-controlled data, and unpickling executes arbitrary code. Users bring either a
  zoo name or an ONNX file (a data-only graph format).
* **Reliability.** Every model here is known to export cleanly to ONNX and to build in
  TensorRT, so a failed run points at your code, not at an exotic operator.

The five cover meaningfully different shapes of workload: a small and a large CNN, a
mobile-optimised CNN (depthwise convolutions, often launch-bound at batch 1), a modern
CNN, and a vision transformer (attention, matmul-heavy - the Tensor Core best case).
"""

from __future__ import annotations

from dataclasses import dataclass

from inferno.core.config import ModelRef


@dataclass(frozen=True)
class ZooEntry:
    name: str
    task: str
    input_shape: tuple[int, ...]
    description: str


ZOO: dict[str, ZooEntry] = {
    "resnet18": ZooEntry(
        "resnet18", "classification", (3, 224, 224), "Small CNN, fast to iterate on"
    ),
    "resnet50": ZooEntry(
        "resnet50", "classification", (3, 224, 224), "The industry's default benchmark CNN"
    ),
    "mobilenet_v3_large": ZooEntry(
        "mobilenet_v3_large", "classification", (3, 224, 224),
        "Mobile CNN: cheap FLOPs, often launch-overhead bound at batch 1",
    ),
    "efficientnet_b0": ZooEntry(
        "efficientnet_b0",
        "classification",
        (3, 224, 224),
        "Modern CNN with heavy fusion opportunities",
    ),
    "vit_b_16": ZooEntry(
        "vit_b_16", "classification", (3, 224, 224),
        "Vision transformer: matmul-heavy, the Tensor Core best case",
    ),
}


def list_zoo() -> list[ZooEntry]:
    return list(ZOO.values())


def get_entry(name: str) -> ZooEntry:
    try:
        return ZOO[name]
    except KeyError:
        raise KeyError(f"unknown zoo model '{name}'. Available: {', '.join(sorted(ZOO))}") from None


def model_ref(name: str, pretrained: bool = True) -> ModelRef:
    entry = get_entry(name)
    return ModelRef(
        name=entry.name,
        source="zoo",
        input_shape=entry.input_shape,
        task=entry.task,
        pretrained=pretrained,
    )


# Weights are a property of the model, not of the run: this seed is deliberately NOT the
# benchmark seed. Every process that materialises an untrained model - the ONNX exporter,
# the PyTorch engine, the reference pass - must produce bit-identical weights, or the
# fidelity check compares two different models and reports a cosine of ~0.
WEIGHTS_SEED = 0


def load_torch_model(name: str, pretrained: bool = True):
    """Instantiate a zoo model.

    `pretrained=False` gives random (but reproducible, see WEIGHTS_SEED) weights. Timing
    is unaffected, since the kernels are identical - which is why tests use it to avoid
    downloading weights. Any *accuracy* claim needs real weights.
    """
    import torch
    import torchvision

    get_entry(name)
    if not pretrained:
        torch.manual_seed(WEIGHTS_SEED)
    return torchvision.models.get_model(name, weights="DEFAULT" if pretrained else None)
