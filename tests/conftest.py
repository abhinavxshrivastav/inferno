"""Shared fixtures.

Every test gets its own data directory, artifact cache and SQLite database, so nothing
leaks between tests and nothing touches the developer's real cache.
"""

from __future__ import annotations

import pytest

from inferno.settings import settings


def cuda_available() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


def pytest_runtest_setup(item):
    if "gpu" in item.keywords and not cuda_available():
        pytest.skip("no CUDA device available")


@pytest.fixture
def isolated_settings(tmp_path, monkeypatch):
    """Redirect this process *and* any run subprocess it spawns.

    Attributes cover the parent; the environment variables cover the spawned children,
    which build their own Settings from scratch (exactly as a deployed worker does).
    """
    values = {
        "data_dir": tmp_path / "data",
        "cache_dir": tmp_path / "cache",
        "database_url": f"sqlite:///{tmp_path / 'test.db'}",
        "worker_token": "test-token",
    }
    env = {
        "data_dir": "INFERNO_DATA_DIR",
        "cache_dir": "INFERNO_CACHE_DIR",
        "database_url": "INFERNO_DATABASE_URL",
        "worker_token": "INFERNO_WORKER_TOKEN",
    }
    for key, value in values.items():
        monkeypatch.setattr(settings, key, value)
        monkeypatch.setenv(env[key], str(value))
    settings.ensure_dirs()
    return settings


@pytest.fixture
def client(isolated_settings):
    """FastAPI test client backed by a throwaway SQLite database."""
    from fastapi.testclient import TestClient

    from inferno.api.main import app
    from inferno.db.session import reset_engine

    reset_engine()
    with TestClient(app) as c:
        yield c
    reset_engine()


@pytest.fixture
def auth():
    return {"Authorization": "Bearer test-token"}
