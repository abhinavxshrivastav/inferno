"""Inferno - GPU inference benchmark & optimization platform.

The package is layered so that each layer can be used (and tested) without the one
above it:

    core/       measurement logic - no web, no DB, no torch at import time
    engines/    one adapter per inference runtime (PyTorch / ONNX Runtime / TensorRT)
    models/     model zoo, ONNX export, artifact cache
    recommend/  constraints -> Pareto frontier -> ranked recommendation
    db/ api/    control plane (FastAPI + SQLAlchemy)
    worker/     the agent that actually touches the GPU
"""

__version__ = "0.1.0"
