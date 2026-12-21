"""Job API routes (/jobs, /jobs/{id}, /jobs/{id}/logs, /jobs/{id}/events SSE)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable

from fastapi import APIRouter, Header, HTTPException
from fastapi.responses import StreamingResponse
from sqlalchemy.orm import Session, sessionmaker

from nova.api.deps import (
    extract_bearer_or_pat,
    resolve_user_login,
    validate_repo_input,
)
from nova.api.schemas import JobCreateRequest
from nova.db.events import list_job_events, record_job_event
from nova.db.models import JobRecord
from nova.queue.tasks import JobQueue


def build_jobs_router(
    session_factory: sessionmaker[Session],
    job_queue: JobQueue,
    github_fetcher: Callable[[str | None], dict[str, Any]],
    require_auth: bool = False,
    allow_local_repo: bool = True,
    workspace_allowlist: Path | None = None,
) -> APIRouter:
    router = APIRouter(prefix="/jobs", tags=["jobs"])

    @router.post("", status_code=202)
    def create_job(
        req: JobCreateRequest,
        x_github_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        token = extract_bearer_or_pat(x_github_token, authorization)
        owner_login = resolve_user_login(token, github_fetcher, require_auth)
        validate_repo_input(
            repo_root=req.repo_root,
            github_repo=req.github_repo,
            allow_local_repo=allow_local_repo,
            workspace_allowlist=workspace_allowlist,
        )

        display_repo = req.github_repo or req.repo_root
        with session_factory() as db:
            job = JobRecord(
                owner_login=owner_login,
                repo_root=display_repo,
                task=req.task,
                status="queued",
            )
            db.add(job)
            db.commit()
            db.refresh(job)
            payload = job.to_dict()

        record_job_event(session_factory, payload["id"], "queued", f"Queued job for {display_repo}.")
        job_queue.enqueue(payload["id"], req, token)
        return payload

    @router.get("")
    def list_jobs(
        limit: int = 50,
        offset: int = 0,
        x_github_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        token = extract_bearer_or_pat(x_github_token, authorization)
        owner_login = resolve_user_login(token, github_fetcher, require_auth)

        with session_factory() as db:
            query = db.query(JobRecord)
            if require_auth:
                query = query.filter(JobRecord.owner_login == owner_login)
            jobs = (
                query.order_by(JobRecord.id.desc())
                .offset(offset)
                .limit(limit)
                .all()
            )
            return [j.to_dict() for j in jobs]

    @router.get("/{job_id}")
    def get_job(
        job_id: int,
        x_github_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        token = extract_bearer_or_pat(x_github_token, authorization)
        owner_login = resolve_user_login(token, github_fetcher, require_auth)

        with session_factory() as db:
            job = db.get(JobRecord, job_id)
            if not job or (require_auth and job.owner_login != owner_login):
                raise HTTPException(status_code=404, detail="Job not found")
            return job.to_dict()

    @router.get("/{job_id}/logs")
    def get_job_logs(
        job_id: int,
        after_id: int = 0,
        x_github_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> list[dict[str, Any]]:
        """Return ordered per-step JobEvent rows (supports incremental ?after_id=)."""
        token = extract_bearer_or_pat(x_github_token, authorization)
        owner_login = resolve_user_login(token, github_fetcher, require_auth)

        with session_factory() as db:
            job = db.get(JobRecord, job_id)
            if not job or (require_auth and job.owner_login != owner_login):
                raise HTTPException(status_code=404, detail="Job not found")

        return list_job_events(session_factory, job_id=job_id, after_id=after_id)

    @router.get("/{job_id}/events")
    async def stream_job_events(
        job_id: int,
        x_github_token: str | None = Header(default=None),
        authorization: str | None = Header(default=None),
    ) -> StreamingResponse:
        """Server-Sent Events stream emitting live per-node step events & job snapshots."""
        token = extract_bearer_or_pat(x_github_token, authorization)
        owner_login = resolve_user_login(token, github_fetcher, require_auth)

        async def _event_stream():
            last_snapshot = ""
            last_event_id = 0
            for _ in range(180):
                with session_factory() as db:
                    job = db.get(JobRecord, job_id)
                    if not job or (require_auth and job.owner_login != owner_login):
                        yield f"event: error\ndata: {json.dumps({'detail': 'Job not found'})}\n\n"
                        return
                    payload = job.to_dict()

                new_events = list_job_events(session_factory, job_id=job_id, after_id=last_event_id)
                for ev in new_events:
                    last_event_id = ev["id"]
                    yield f"event: step\ndata: {json.dumps(ev)}\n\n"

                serialized = json.dumps(payload)
                if serialized != last_snapshot:
                    yield f"event: job\ndata: {serialized}\n\n"
                    last_snapshot = serialized

                if payload["status"] in ("completed", "failed"):
                    return
                await asyncio.sleep(0.5)

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    return router
