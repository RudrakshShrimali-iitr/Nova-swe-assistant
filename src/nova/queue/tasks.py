"""Job queue, bounded concurrency, per-job timeouts, and crash recovery."""

from __future__ import annotations

import inspect
import json
import os
import shutil
from concurrent.futures import Future, ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from sqlalchemy.orm import Session, sessionmaker

from nova.api.schemas import JobCreateRequest
from nova.db.events import record_job_event
from nova.db.models import JobRecord
from nova.integrations.github_client import create_branch_commit_and_pr

REDIS_QUEUE_KEY = "nova:job_queue"
DEFAULT_MAX_CONCURRENCY = 2
DEFAULT_JOB_TIMEOUT_SEC = 300


def recover_stale_jobs(session_factory: sessionmaker[Session]) -> int:
    """Mark any jobs left in 'running' state after a crash/restart as failed."""
    with session_factory() as db:
        stale = db.query(JobRecord).filter(JobRecord.status == "running").all()
        for job in stale:
            job.status = "failed"
            job.error = "Job interrupted by server or worker restart."
            job.finished_at = datetime.now(timezone.utc)
        if stale:
            db.commit()
        for job in stale:
            record_job_event(
                session_factory,
                job.id,
                "failed",
                "Job interrupted by server or worker restart.",
            )
        return len(stale)


def execute_job(
    job_id: int,
    req: JobCreateRequest,
    session_factory: sessionmaker[Session],
    runner: Callable[[JobCreateRequest], dict[str, Any]],
    ws_dir: Path,
    clone_repo: Callable[[str, Path, str | None], Path],
    github_token: str | None = None,
    timeout_sec: int = DEFAULT_JOB_TIMEOUT_SEC,
) -> None:
    """Execute a single Nova job with per-job timeout enforcement."""
    with session_factory() as db:
        job = db.get(JobRecord, job_id)
        if not job:
            return
        job.status = "running"
        job.started_at = datetime.now(timezone.utc)
        db.commit()

    def _on_event(step: str, message: str, data: dict[str, Any] | None = None) -> None:
        record_job_event(session_factory, job_id, step, message, data)
        if step == "planning" and data and data.get("plan"):
            with session_factory() as db:
                row = db.get(JobRecord, job_id)
                if row:
                    row.plan = str(data["plan"])
                    db.commit()

    job_ws = ws_dir / f"job-{job_id}"
    cleaned_ws = False
    param_count = len(inspect.signature(runner).parameters)

    def _run_inner() -> tuple[dict[str, Any], JobCreateRequest]:
        nonlocal cleaned_ws
        effective_req = req
        if req.github_repo and not req.repo_root:
            cleaned_ws = True
            _on_event("cloning", f"Cloning {req.github_repo}...")
            cloned_path = clone_repo(req.github_repo, job_ws, github_token)
            effective_req = req.model_copy(update={"repo_root": str(cloned_path)})
            with session_factory() as db:
                job = db.get(JobRecord, job_id)
                if job:
                    job.repo_root = req.github_repo
                    db.commit()
        if param_count >= 3:
            return runner(effective_req, _on_event, job_id), effective_req  # type: ignore[call-arg]
        if param_count >= 2:
            return runner(effective_req, _on_event), effective_req  # type: ignore[call-arg]
        return runner(effective_req), effective_req

    try:
        with ThreadPoolExecutor(max_workers=1) as timeout_pool:
            fut = timeout_pool.submit(_run_inner)
            try:
                result, effective_req = fut.result(timeout=timeout_sec)
            except FuturesTimeoutError:
                raise TimeoutError(f"Job timed out after {timeout_sec}s.") from None

        pr_url = ""
        if effective_req.github_repo and result.get("tests_passed"):
            _on_event("pr", f"Creating PR for {effective_req.github_repo}...")
            review_md = str(result.get("review_markdown", "")).strip()
            pr_body = result.get("final_answer", "")
            if review_md:
                pr_body = f"{pr_body}\n\n{review_md}".strip()
            pr_res = create_branch_commit_and_pr(
                repo_root=Path(effective_req.repo_root),
                github_repo=effective_req.github_repo,
                branch_name=f"nova/job-{job_id}",
                title=f"Nova fix: {effective_req.task[:60]}",
                body=pr_body,
                base_branch=effective_req.base_branch,
                github_token=github_token,
                dry_run=effective_req.pr_dry_run,
            )
            pr_url = pr_res.pr_url
            _on_event("pr", f"PR ready: {pr_url}", {"pr_url": pr_url})

        with session_factory() as db:
            job = db.get(JobRecord, job_id)
            if job:
                job.status = "completed"
                job.plan = result.get("plan", "")
                job.tests_passed = bool(result.get("tests_passed", False))
                job.test_retries = int(result.get("test_retries", 0))
                job.cost_usd = float(result.get("cost_usd", 0.0))
                job.final_answer = result.get("final_answer", "")
                job.diff = str(result.get("diff", ""))
                job.review_markdown = str(result.get("review_markdown", ""))
                job.pr_url = pr_url
                job.finished_at = datetime.now(timezone.utc)
                db.commit()
        _on_event("completed", "Job completed.", {"tests_passed": bool(result.get("tests_passed", False))})
    except Exception as exc:
        with session_factory() as db:
            job = db.get(JobRecord, job_id)
            if job:
                job.status = "failed"
                job.error = str(exc)
                job.finished_at = datetime.now(timezone.utc)
                db.commit()
        _on_event("failed", str(exc))
    finally:
        if cleaned_ws and job_ws.exists():
            shutil.rmtree(job_ws, ignore_errors=True)


class JobQueue:
    """Bounded job queue: uses Redis when NOVA_REDIS_URL is set, else a bounded local pool."""

    def __init__(
        self,
        session_factory: sessionmaker[Session],
        runner: Callable[[JobCreateRequest], dict[str, Any]],
        ws_dir: Path,
        clone_repo: Callable[[str, Path, str | None], Path],
        redis_url: str | None = None,
        max_concurrency: int | None = None,
        job_timeout_sec: int | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.runner = runner
        self.ws_dir = ws_dir
        self.clone_repo = clone_repo
        self.redis_url = (redis_url if redis_url is not None else os.getenv("NOVA_REDIS_URL", "")).strip()
        self.max_concurrency = max_concurrency or int(
            os.getenv("NOVA_MAX_CONCURRENCY", str(DEFAULT_MAX_CONCURRENCY))
        )
        self.job_timeout_sec = job_timeout_sec or int(
            os.getenv("NOVA_JOB_TIMEOUT_SEC", str(DEFAULT_JOB_TIMEOUT_SEC))
        )
        self._executor: ThreadPoolExecutor | None = None
        self._redis = None

        if self.redis_url:
            import redis

            self._redis = redis.Redis.from_url(self.redis_url, decode_responses=True)
            self.mode = "redis"
        else:
            self._executor = ThreadPoolExecutor(
                max_workers=self.max_concurrency,
                thread_name_prefix="nova-worker",
            )
            self.mode = "local-bounded"

    def enqueue(
        self,
        job_id: int,
        req: JobCreateRequest,
        github_token: str | None = None,
    ) -> Future[None] | None:
        """Enqueue a job for bounded background execution."""
        if self._redis is not None:
            payload = {
                "job_id": job_id,
                "req": req.model_dump(),
                "github_token": github_token,
            }
            self._redis.rpush(REDIS_QUEUE_KEY, json.dumps(payload))
            return None

        assert self._executor is not None
        return self._executor.submit(
            execute_job,
            job_id,
            req,
            self.session_factory,
            self.runner,
            self.ws_dir,
            self.clone_repo,
            github_token,
            self.job_timeout_sec,
        )

    def shutdown(self, wait: bool = True) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=wait)
        if self._redis is not None:
            self._redis.close()
