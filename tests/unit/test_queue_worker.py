"""Unit tests for bounded JobQueue, per-job timeouts, and stale job crash recovery."""

import time
from pathlib import Path

from fastapi.testclient import TestClient

from nova.api.main import create_app
from nova.api.schemas import JobCreateRequest
from nova.db.models import JobRecord
from nova.db.session import create_session_factory
from nova.queue.tasks import recover_stale_jobs


def test_recover_stale_running_jobs_on_startup(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'recover.db').as_posix()}"
    sf = create_session_factory(db_url)
    with sf() as db:
        db.add(JobRecord(repo_root="r1", task="t1", status="running"))
        db.add(JobRecord(repo_root="r2", task="t2", status="completed"))
        db.commit()

    count = recover_stale_jobs(sf)
    assert count == 1

    with sf() as db:
        jobs = db.query(JobRecord).order_by(JobRecord.id.asc()).all()
        assert jobs[0].status == "failed"
        assert "restart" in jobs[0].error
        assert jobs[1].status == "completed"


def test_job_timeout_marks_job_failed(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'timeout.db').as_posix()}"

    def slow_runner(_req: JobCreateRequest) -> dict:
        time.sleep(2.0)
        return {"tests_passed": True}

    app = create_app(
        database_url=db_url,
        agent_runner=slow_runner,
        max_concurrency=1,
        job_timeout_sec=1,
    )

    with TestClient(app) as client:
        res = client.post("/jobs", json={"repo_root": str(tmp_path), "task": "slow"})
        assert res.status_code == 202
        job_id = res.json()["id"]

        for _ in range(30):
            data = client.get(f"/jobs/{job_id}").json()
            if data["status"] in ("completed", "failed"):
                break
            time.sleep(0.1)

        assert data["status"] == "failed"
        assert "timed out" in data["error"]
