"""Phase 6: SQLAlchemy 2.0 job persistence (SQLite default, PostgreSQL ready)."""

from __future__ import annotations

import os
from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Integer, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column, sessionmaker


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class JobRecord(Base):
    """Represents a single Nova SWE assistant run."""

    __tablename__ = "nova_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    repo_root: Mapped[str] = mapped_column(String(512))
    task: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    plan: Mapped[str] = mapped_column(Text, default="")
    tests_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    test_retries: Mapped[int] = mapped_column(Integer, default=0)
    final_answer: Mapped[str] = mapped_column(Text, default="")
    pr_url: Mapped[str] = mapped_column(String(512), default="")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "repo_root": self.repo_root,
            "task": self.task,
            "status": self.status,
            "plan": self.plan,
            "tests_passed": self.tests_passed,
            "test_retries": self.test_retries,
            "final_answer": self.final_answer,
            "pr_url": self.pr_url,
            "error": self.error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }


def get_database_url() -> str:
    """Read NOVA_DATABASE_URL from env, defaulting to local SQLite."""
    return os.getenv("NOVA_DATABASE_URL", "sqlite:///./nova_jobs.db")


def create_session_factory(database_url: str | None = None) -> sessionmaker[Session]:
    """Create SQLAlchemy engine, initialize tables, and return sessionmaker."""
    url = database_url or get_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}
    engine = create_engine(url, connect_args=connect_args)
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)
