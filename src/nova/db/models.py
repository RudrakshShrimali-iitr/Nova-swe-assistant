"""SQLAlchemy 2.0 ORM models."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column


class Base(DeclarativeBase):
    """SQLAlchemy declarative base."""


class JobRecord(Base):
    """Represents a single Nova SWE assistant run."""

    __tablename__ = "nova_jobs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    owner_login: Mapped[str] = mapped_column(String(128), default="")
    repo_root: Mapped[str] = mapped_column(String(512))
    task: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    plan: Mapped[str] = mapped_column(Text, default="")
    tests_passed: Mapped[bool] = mapped_column(Boolean, default=False)
    test_retries: Mapped[int] = mapped_column(Integer, default=0)
    cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    final_answer: Mapped[str] = mapped_column(Text, default="")
    diff: Mapped[str] = mapped_column(Text, default="")
    review_markdown: Mapped[str] = mapped_column(Text, default="")
    pr_url: Mapped[str] = mapped_column(String(512), default="")
    error: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )
    started_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=None,
    )
    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
        default=None,
    )

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "owner_login": self.owner_login,
            "repo_root": self.repo_root,
            "task": self.task,
            "status": self.status,
            "plan": self.plan,
            "tests_passed": self.tests_passed,
            "test_retries": self.test_retries,
            "cost_usd": self.cost_usd,
            "final_answer": self.final_answer,
            "diff": self.diff,
            "review_markdown": self.review_markdown,
            "pr_url": self.pr_url,
            "error": self.error,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "started_at": self.started_at.isoformat() if self.started_at else None,
            "finished_at": self.finished_at.isoformat() if self.finished_at else None,
        }


class JobEvent(Base):
    """Per-step live execution event for a Nova job."""

    __tablename__ = "nova_job_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    job_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nova_jobs.id", ondelete="CASCADE"),
        index=True,
    )
    step: Mapped[str] = mapped_column(String(64))
    message: Mapped[str] = mapped_column(Text)
    data_json: Mapped[str] = mapped_column(Text, default="{}")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
    )

    def to_dict(self) -> dict:
        import json

        try:
            data = json.loads(self.data_json) if self.data_json else {}
        except json.JSONDecodeError:
            data = {}
        return {
            "id": self.id,
            "job_id": self.job_id,
            "step": self.step,
            "message": self.message,
            "data": data,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }
