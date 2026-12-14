"""Content-addressed artifact cache.

Derived artifacts (ONNX exports, FP16 graphs, TensorRT engines) are expensive to produce
and cheap to get wrong. Keying them by a hash of *everything that affects the bytes*
means a stale artifact can never be silently reused - if any input changes, the key
changes and the artifact is rebuilt.
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def key_from(*parts: object, length: int = 20) -> str:
    payload = "|".join(str(p) for p in parts)
    return hashlib.sha256(payload.encode()).hexdigest()[:length]
