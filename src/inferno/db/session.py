"""Engine/session management.

SQLite is the default so `inferno api` works with zero infrastructure; PostgreSQL is a
one-line env change for deployment. The same ORM code serves both - the only dialect
difference that matters is `FOR UPDATE SKIP LOCKED` in the queue, which SQLAlchemy simply
omits on SQLite (safe there, because SQLite serialises writers anyway).
"""

from __future__ import annotations

from collections.abc import Generator
from contextlib import contextmanager

from sqlalchemy import create_engine, event
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from inferno.db.models import Base
from inferno.settings import settings

_engine: Engine | None = None
_SessionLocal: sessionmaker[Session] | None = None


def _configure_sqlite(dbapi_connection, _record) -> None:
    cur = dbapi_connection.cursor()
    # WAL lets the worker poll while the API writes instead of tripping over
    # "database is locked"; busy_timeout absorbs the rest.
    cur.execute("PRAGMA journal_mode=WAL")
    cur.execute("PRAGMA busy_timeout=5000")
    cur.execute("PRAGMA foreign_keys=ON")
    cur.close()


def get_engine(url: str | None = None) -> Engine:
    global _engine, _SessionLocal
    if _engine is not None and url is None:
        return _engine
    db_url = url or settings.database_url
    connect_args = {"check_same_thread": False} if db_url.startswith("sqlite") else {}
    engine = create_engine(db_url, connect_args=connect_args, pool_pre_ping=True, future=True)
    if db_url.startswith("sqlite"):
        event.listen(engine, "connect", _configure_sqlite)
    _engine = engine
    _SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    return engine


def init_db(url: str | None = None) -> Engine:
    """Create tables if they do not exist.

    Fine for SQLite and first runs; Alembic owns schema changes once data matters.
    """
    engine = get_engine(url)
    Base.metadata.create_all(engine)
    return engine


def session_factory() -> sessionmaker[Session]:
    if _SessionLocal is None:
        get_engine()
    assert _SessionLocal is not None
    return _SessionLocal


@contextmanager
def session_scope() -> Generator[Session, None, None]:
    db = session_factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency."""
    db = session_factory()()
    try:
        yield db
    finally:
        db.close()


def reset_engine() -> None:
    """Tests point the app at a throwaway database."""
    global _engine, _SessionLocal
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _SessionLocal = None
