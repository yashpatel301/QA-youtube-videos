"""Database engine and small query helpers (plain SQL via SQLAlchemy Core)."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Connection, Engine

from tubeqa.config import get_settings


@lru_cache
def get_engine() -> Engine:
    return create_engine(get_settings().database_url, pool_pre_ping=True, future=True)


@contextmanager
def connect() -> Connection:
    """Transactional connection: commits on success, rolls back on error."""
    with get_engine().begin() as conn:
        yield conn


def fetch_all(sql: str, **params) -> list[dict]:
    with connect() as conn:
        return [dict(r._mapping) for r in conn.execute(text(sql), params)]


def fetch_one(sql: str, **params) -> dict | None:
    rows = fetch_all(sql, **params)
    return rows[0] if rows else None


def execute(sql: str, **params) -> int:
    with connect() as conn:
        return conn.execute(text(sql), params).rowcount


def vec_literal(vec: list[float]) -> str:
    """pgvector text format, used with CAST(:v AS vector)."""
    return "[" + ",".join(f"{x:.7f}" for x in vec) + "]"


def ping() -> bool:
    try:
        fetch_one("SELECT 1 AS ok")
        return True
    except Exception:
        return False


MIGRATIONS_DIR = Path(__file__).resolve().parent.parent / "db" / "migrations"


def migrate() -> list[str]:
    """Apply db/migrations/*.sql in order. Every file is idempotent, so this runs on each API start."""
    applied = []
    for f in sorted(MIGRATIONS_DIR.glob("*.sql")):
        with get_engine().begin() as conn:
            conn.exec_driver_sql(f.read_text())
        applied.append(f.name)
    return applied
