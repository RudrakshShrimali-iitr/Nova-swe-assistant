"""Standalone Redis worker process (`python -m nova.queue.worker`)."""

from __future__ import annotations

import json
import os
import signal
from pathlib import Path

import redis

from nova.api.main import _default_agent_runner
from nova.api.schemas import JobCreateRequest
from nova.db.session import create_session_factory
from nova.integrations.github_client import clone_or_update_repo
from nova.queue.tasks import (
    DEFAULT_JOB_TIMEOUT_SEC,
    REDIS_QUEUE_KEY,
    execute_job,
    recover_stale_jobs,
)


def run_worker() -> None:
    redis_url = os.getenv("NOVA_REDIS_URL", "redis://localhost:6379/0")
    timeout_sec = int(os.getenv("NOVA_JOB_TIMEOUT_SEC", str(DEFAULT_JOB_TIMEOUT_SEC)))
    ws_dir = Path(os.getenv("NOVA_WORKSPACES_DIR", ".nova_workspaces"))

    session_factory = create_session_factory()
    recovered = recover_stale_jobs(session_factory)
    if recovered:
        print(f"[Worker] Recovered {recovered} stale running job(s).")

    client = redis.Redis.from_url(redis_url, decode_responses=True)
    running = True

    def _stop(*_args) -> None:
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    print(f"[Worker] Listening on {redis_url} (queue={REDIS_QUEUE_KEY})...")
    while running:
        item = client.blpop(REDIS_QUEUE_KEY, timeout=2)
        if not item:
            continue
        _, raw_payload = item
        data = json.loads(raw_payload)
        job_id = int(data["job_id"])
        req = JobCreateRequest(**data["req"])
        token = data.get("github_token")
        print(f"[Worker] Processing job #{job_id}...")
        execute_job(
            job_id=job_id,
            req=req,
            session_factory=session_factory,
            runner=_default_agent_runner,
            ws_dir=ws_dir,
            clone_repo=clone_or_update_repo,
            github_token=token,
            timeout_sec=timeout_sec,
        )
        print(f"[Worker] Finished job #{job_id}.")


if __name__ == "__main__":
    run_worker()
