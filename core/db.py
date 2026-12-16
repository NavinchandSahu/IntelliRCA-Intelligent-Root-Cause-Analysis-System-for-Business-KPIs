"""Database layer (SQLAlchemy).

Works with MySQL (``mysql+pymysql://user:pass@host/db``) and falls back to a local
SQLite file when ``DATABASE_URL`` is not set, so the app runs out of the box.
The table is created automatically - fixes the original app crashing on a fresh DB.
"""
from __future__ import annotations

from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from sqlalchemy import (
    BigInteger,
    Column,
    DateTime,
    Float,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    delete,
    insert,
    select,
)
from sqlalchemy.engine import Engine

metadata = MetaData()

upload_history = Table(
    "upload_history",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("file_name", String(255), nullable=False),  # original name shown to the user
    Column("stored_name", String(300), nullable=False),  # safe on-disk name
    Column("file_hash", String(64), nullable=False, unique=True),
    Column("file_size", BigInteger, nullable=False, default=0),
    Column("uploaded_at", DateTime, nullable=False),
    Column("n_rows", Integer, nullable=False, default=0),
    Column("revenue", Float),
    Column("cost", Float),
    Column("profit", Float),
)


@lru_cache(maxsize=4)
def get_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite:///"):
        Path(database_url.replace("sqlite:///", "", 1)).parent.mkdir(parents=True, exist_ok=True)
    engine = create_engine(database_url, pool_pre_ping=True, future=True)
    metadata.create_all(engine)
    return engine


def add_upload(
    engine: Engine,
    *,
    file_name: str,
    stored_name: str,
    digest: str,
    size: int,
    n_rows: int = 0,
    kpis: dict[str, Any] | None = None,
) -> tuple[int, bool]:
    """Register an upload. Returns ``(id, created)``; identical content is de-duplicated."""
    kpis = kpis or {}
    with engine.begin() as conn:
        existing = conn.execute(
            select(upload_history.c.id).where(upload_history.c.file_hash == digest)
        ).scalar()
        if existing is not None:
            return int(existing), False
        result = conn.execute(
            insert(upload_history).values(
                file_name=file_name,
                stored_name=stored_name,
                file_hash=digest,
                file_size=size,
                uploaded_at=datetime.now().replace(microsecond=0),
                n_rows=n_rows,
                revenue=kpis.get("revenue"),
                cost=kpis.get("cost"),
                profit=kpis.get("profit"),
            )
        )
        return int(result.inserted_primary_key[0]), True


def update_kpis(engine: Engine, upload_id: int, n_rows: int, kpis: dict[str, Any]) -> None:
    with engine.begin() as conn:
        conn.execute(
            upload_history.update()
            .where(upload_history.c.id == upload_id)
            .values(n_rows=n_rows, revenue=kpis.get("revenue"), cost=kpis.get("cost"), profit=kpis.get("profit"))
        )


def list_uploads(engine: Engine) -> list[dict[str, Any]]:
    with engine.connect() as conn:
        rows = conn.execute(
            select(upload_history).order_by(upload_history.c.uploaded_at.desc(), upload_history.c.id.desc())
        ).mappings()
        return [dict(r) for r in rows]


def get_upload(engine: Engine, upload_id: int) -> dict[str, Any] | None:
    with engine.connect() as conn:
        row = conn.execute(select(upload_history).where(upload_history.c.id == upload_id)).mappings().first()
        return dict(row) if row else None


def delete_upload(engine: Engine, upload_id: int) -> None:
    with engine.begin() as conn:
        conn.execute(delete(upload_history).where(upload_history.c.id == upload_id))
