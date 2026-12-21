"""Unit tests for Issue #2: Per-user auth, repo_root validation, strict Docker, & workspace cleanup."""

import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from nova.api.main import create_app
from nova.api.schemas import JobCreateRequest
from nova.phase4_sandbox import create_sandbox


def test_auth_isolates_jobs_per_user(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'auth.db').as_posix()}"

    def fake_fetcher(token: str | None) -> dict:
        if token == "tok_alice":
            return {"user": {"login": "alice"}, "repos": []}
        if token == "tok_bob":
            return {"user": {"login": "bob"}, "repos": []}
        raise RuntimeError("Invalid token")

    def fake_runner(_req: JobCreateRequest) -> dict:
        return {"tests_passed": True, "final_answer": "ok"}

    app = create_app(
        database_url=db_url,
        agent_runner=fake_runner,
        github_fetcher=fake_fetcher,
        require_auth=True,
        allow_local_repo=True,
    )

    with TestClient(app) as client:
        # Unauthenticated requests rejected with 401
        assert client.get("/jobs").status_code == 401
        assert client.post("/jobs", json={"repo_root": str(tmp_path), "task": "t"}).status_code == 401

        # Alice creates a job
        r_alice = client.post(
            "/jobs",
            headers={"X-GitHub-Token": "tok_alice"},
            json={"repo_root": str(tmp_path), "task": "alice task"},
        )
        assert r_alice.status_code == 202
        alice_id = r_alice.json()["id"]
        assert r_alice.json()["owner_login"] == "alice"

        # Bob cannot see Alice's job in list or by id
        assert client.get("/jobs", headers={"X-GitHub-Token": "tok_bob"}).json() == []
        assert client.get(f"/jobs/{alice_id}", headers={"X-GitHub-Token": "tok_bob"}).status_code == 404

        # Alice can see her own job
        assert client.get(f"/jobs/{alice_id}", headers={"X-GitHub-Token": "tok_alice"}).status_code == 200


def test_repo_root_validation_blocks_arbitrary_host_paths(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'val.db').as_posix()}"

    app_no_local = create_app(
        database_url=db_url,
        agent_runner=lambda _r: {"tests_passed": True},
        allow_local_repo=False,
    )
    with TestClient(app_no_local) as client:
        res = client.post("/jobs", json={"repo_root": "/etc", "task": "read"})
        assert res.status_code == 400
        assert "disabled" in res.json()["detail"]

    allowed_dir = tmp_path / "allowed"
    allowed_dir.mkdir()
    app_allowlist = create_app(
        database_url=f"sqlite:///{(tmp_path / 'val2.db').as_posix()}",
        agent_runner=lambda _r: {"tests_passed": True},
        allow_local_repo=True,
        workspace_allowlist=allowed_dir,
    )
    with TestClient(app_allowlist) as client:
        bad = client.post("/jobs", json={"repo_root": "../outside", "task": "read"})
        assert bad.status_code == 400


def test_strict_sandbox_refuses_host_fallback(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("nova.phase4_sandbox.is_docker_available", lambda: False)
    with pytest.raises(RuntimeError, match="Strict sandbox mode requires Docker"):
        create_sandbox(tmp_path, mode="auto", strict=True)


def test_per_job_workspace_is_isolated_and_cleaned_up(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'ws.db').as_posix()}"
    ws_root = tmp_path / "workspaces"
    seen_paths: list[Path] = []

    def fake_cloner(_repo: str, job_ws: Path, _token: str | None) -> Path:
        job_ws.mkdir(parents=True, exist_ok=True)
        (job_ws / "file.txt").write_text("hi", encoding="utf-8")
        return job_ws

    def fake_runner(req: JobCreateRequest) -> dict:
        seen_paths.append(Path(req.repo_root))
        return {"tests_passed": False, "final_answer": "done"}

    app = create_app(
        database_url=db_url,
        agent_runner=fake_runner,
        workspaces_dir=ws_root,
        repo_cloner=fake_cloner,
    )
    with TestClient(app) as client:
        res = client.post("/jobs", json={"github_repo": "octocat/demo", "task": "check"})
        assert res.status_code == 202
        job_id = res.json()["id"]

        for _ in range(30):
            data = client.get(f"/jobs/{job_id}").json()
            if data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert data["status"] == "completed"
        assert len(seen_paths) == 1
        assert seen_paths[0].name == f"job-{job_id}"
        assert not seen_paths[0].exists()
