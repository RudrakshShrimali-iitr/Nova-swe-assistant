"""Helpers for recording and querying per-step JobEvent rows."""

from __future__ import annotations

import json
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from nova.db.models import JobEvent


def record_job_event(
    session_factory: sessionmaker[Session],
    job_id: int,
    step: str,
    message: str,
    data: dict[str, Any] | None = None,
) -> JobEvent | None:
    """Persist a single JobEvent row without letting logging errors break execution."""
    try:
        with session_factory() as db:
            event = JobEvent(
                job_id=job_id,
                step=step,
                message=message,
                data_json=json.dumps(data or {}),
            )
            db.add(event)
            db.commit()
            db.refresh(event)
            return event
    except Exception:
        return None


def list_job_events(
    session_factory: sessionmaker[Session],
    job_id: int,
    after_id: int = 0,
) -> list[dict[str, Any]]:
    """Return ordered JobEvent dicts for job_id with id > after_id."""
    with session_factory() as db:
        rows = (
            db.query(JobEvent)
            .filter(JobEvent.job_id == job_id, JobEvent.id > after_id)
            .order_by(JobEvent.id.asc())
            .all()
        )
        return [r.to_dict() for r in rows]
