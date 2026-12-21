"""Unit & API tests for Phase 6 FastAPI + SQLAlchemy + GitHub PR dry-run."""

import subprocess
import time
from pathlib import Path

from fastapi.testclient import TestClient

from nova.phase6_api import JobCreateRequest, create_app
from nova.phase6_github import create_branch_commit_and_pr


def test_github_pr_dry_run_creates_branch_and_commit(tmp_path: Path) -> None:
    subprocess.run(["git", "init"], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "nova@example.com"],
        cwd=str(tmp_path),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Nova"],
        cwd=str(tmp_path),
        check=True,
        capture_output=True,
    )
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(tmp_path), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(tmp_path), check=True, capture_output=True)

    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    pr_res = create_branch_commit_and_pr(
        repo_root=tmp_path,
        github_repo="user/demo",
        branch_name="nova/fix-1",
        title="Fix x",
        body="Updated x to 2",
        dry_run=True,
    )

    assert pr_res.committed is True
    assert pr_res.dry_run is True
    assert pr_res.branch == "nova/fix-1"
    assert pr_res.pr_url == "https://github.com/user/demo/pull/dry-run-nova/fix-1"


def test_fastapi_jobs_lifecycle(tmp_path: Path) -> None:
    db_path = tmp_path / "test_jobs.db"

    def fake_runner(req: JobCreateRequest) -> dict:
        return {
            "plan": "1. Fix bug\n2. Run tests",
            "tests_passed": True,
            "test_retries": 0,
            "final_answer": "All tests pass.",
        }

    app = create_app(
        database_url=f"sqlite:///{db_path.as_posix()}",
        agent_runner=fake_runner,
    )

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "ok"

        created = client.post(
            "/jobs",
            json={"repo_root": str(tmp_path), "task": "Fix bug"},
        )
        assert created.status_code == 202
        job_id = created.json()["id"]

        for _ in range(30):
            fetched = client.get(f"/jobs/{job_id}")
            assert fetched.status_code == 200
            data = fetched.json()
            if data["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert data["status"] == "completed"
        assert data["tests_passed"] is True
        assert data["plan"] == "1. Fix bug\n2. Run tests"

        all_jobs = client.get("/jobs")
        assert all_jobs.status_code == 200
        assert len(all_jobs.json()) == 1


def test_github_repos_endpoint_and_clone_job_flow(tmp_path: Path) -> None:
    db_path = tmp_path / "test_gh_jobs.db"
    cloned_repo = tmp_path / "cloned"
    cloned_repo.mkdir()
    subprocess.run(["git", "init"], cwd=str(cloned_repo), check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "nova@example.com"],
        cwd=str(cloned_repo),
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Nova"],
        cwd=str(cloned_repo),
        check=True,
        capture_output=True,
    )
    (cloned_repo / "README.md").write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(cloned_repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=str(cloned_repo), check=True, capture_output=True)

    def fake_github_fetcher(token: str | None) -> dict:
        assert token == "ghp_test123"
        return {
            "user": {"login": "octocat", "avatar_url": "", "html_url": ""},
            "repos": [{"full_name": "octocat/demo", "default_branch": "main", "private": False}],
        }

    def fake_cloner(github_repo: str, ws_dir: Path, token: str | None) -> Path:
        assert github_repo == "octocat/demo"
        assert token == "ghp_test123"
        return cloned_repo

    def fake_runner(req: JobCreateRequest) -> dict:
        assert req.repo_root == str(cloned_repo)
        (cloned_repo / "README.md").write_text("fixed by nova\n", encoding="utf-8")
        return {
            "plan": "1. Update README",
            "tests_passed": True,
            "test_retries": 0,
            "final_answer": "Updated README.",
        }

    app = create_app(
        database_url=f"sqlite:///{db_path.as_posix()}",
        agent_runner=fake_runner,
        workspaces_dir=tmp_path / "ws",
        github_fetcher=fake_github_fetcher,
        repo_cloner=fake_cloner,
    )

    with TestClient(app) as client:
        repos_resp = client.get("/github/repos", headers={"X-GitHub-Token": "ghp_test123"})
        assert repos_resp.status_code == 200
        assert repos_resp.json()["user"]["login"] == "octocat"
        assert repos_resp.json()["repos"][0]["full_name"] == "octocat/demo"

        job_resp = client.post(
            "/jobs",
            headers={"X-GitHub-Token": "ghp_test123"},
            json={"github_repo": "octocat/demo", "task": "Update README", "pr_dry_run": True},
        )
        assert job_resp.status_code == 202
        job_id = job_resp.json()["id"]

        for _ in range(30):
            fetched = client.get(f"/jobs/{job_id}").json()
            if fetched["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert fetched["status"] == "completed"
        assert fetched["repo_root"] == "octocat/demo"
        assert fetched["pr_url"] == f"https://github.com/octocat/demo/pull/dry-run-nova/job-{job_id}"


def test_pr_refuses_to_touch_parent_git_repo(tmp_path: Path) -> None:
    import pytest

    parent = tmp_path / "nova_parent"
    parent.mkdir()
    subprocess.run(["git", "init"], cwd=str(parent), check=True, capture_output=True)
    nested_no_git = parent / ".nova_workspaces" / "job-99"
    nested_no_git.mkdir(parents=True)

    with pytest.raises(RuntimeError, match="does not have its own .git"):
        create_branch_commit_and_pr(
            repo_root=nested_no_git,
            github_repo="user/demo",
            branch_name="nova/job-99",
            title="Should fail safely",
            body="Nope",
            dry_run=True,
        )
