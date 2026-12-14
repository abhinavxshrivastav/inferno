"""Process-wide settings, all overridable by environment variable.

Deliberately plain (no pydantic-settings dependency): the worker subprocess reads these
too, and it must start fast.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def _path_env(name: str, default: Path) -> Path:
    raw = os.environ.get(name)
    return Path(raw).expanduser() if raw else default


@dataclass  # mutable on purpose: tests redirect the data/cache dirs and the database URL
class Settings:
    # Where uploaded models, ONNX exports and run working directories live.
    data_dir: Path
    # Content-addressed cache for ONNX exports and TensorRT engines.
    cache_dir: Path
    # SQLite by default so `inferno api` works with zero infrastructure.
    database_url: str
    # Shared secret between the control plane and GPU workers.
    worker_token: str
    api_url: str
    gpu_index: int

    @property
    def engine_cache_dir(self) -> Path:
        return self.cache_dir / "engines"

    @property
    def onnx_cache_dir(self) -> Path:
        return self.cache_dir / "onnx"

    def ensure_dirs(self) -> None:
        for d in (self.data_dir, self.cache_dir, self.engine_cache_dir, self.onnx_cache_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_settings() -> Settings:
    home = Path.home()
    return Settings(
        data_dir=_path_env("INFERNO_DATA_DIR", home / ".local" / "share" / "inferno"),
        cache_dir=_path_env("INFERNO_CACHE_DIR", home / ".cache" / "inferno"),
        database_url=os.environ.get("INFERNO_DATABASE_URL", "sqlite:///./inferno.db"),
        worker_token=os.environ.get("INFERNO_WORKER_TOKEN", "dev-token"),
        api_url=os.environ.get("INFERNO_API_URL", "http://127.0.0.1:8000"),
        gpu_index=int(os.environ.get("INFERNO_GPU_INDEX", "0")),
    )


settings = load_settings()
