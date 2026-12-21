"""Database engine and session factory (Postgres via Alembic; SQLite auto-init for unit tests)."""

from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from nova.config import get_settings
from nova.db.models import Base


def create_session_factory(
    database_url: str | None = None,
    auto_create: bool | None = None,
) -> sessionmaker[Session]:
    """Create SQLAlchemy engine and return sessionmaker.

    For PostgreSQL, schema is owned by Alembic migrations (`alembic upgrade head`).
    For SQLite local dev/tests, tables are auto-created unless auto_create=False.
    """
    url = database_url or get_settings().database_url
    is_sqlite = url.startswith("sqlite")
    connect_args = {"check_same_thread": False} if is_sqlite else {}
    engine = create_engine(url, connect_args=connect_args)
    should_create = is_sqlite if auto_create is None else auto_create
    if should_create:
        Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
