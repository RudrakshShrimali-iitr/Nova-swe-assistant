"""Phase 6: FastAPI backend for GitHub repo selection, Nova job execution, and PRs."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from nova.phase1_agent import build_client_from_env
from nova.phase4_agent import run_phase4
from nova.phase6_db import JobRecord, create_session_factory
from nova.phase6_github import (
    clone_or_update_repo,
    create_branch_commit_and_pr,
    get_github_user_and_repos,
)


class JobCreateRequest(BaseModel):
    repo_root: str = ""
    task: str
    test_command: str = "python -B -m unittest discover -v"
    sandbox_mode: str = "auto"
    github_repo: str | None = None
    base_branch: str = "main"
    pr_dry_run: bool = True


def _default_agent_runner(req: JobCreateRequest) -> dict[str, Any]:
    client, model = build_client_from_env()
    state = run_phase4(
        client=client,
        model=model,
        repo_root=Path(req.repo_root),
        task=req.task,
        test_command=req.test_command,
        sandbox_mode=req.sandbox_mode,
        verbose=True,
    )
    return dict(state)


def create_app(
    database_url: str | None = None,
    agent_runner: Callable[[JobCreateRequest], dict[str, Any]] | None = None,
    workspaces_dir: Path | None = None,
    github_fetcher: Callable[[str | None], dict[str, Any]] | None = None,
    repo_cloner: Callable[[str, Path, str | None], Path] | None = None,
) -> FastAPI:
    """Create the Nova FastAPI application."""
    session_factory = create_session_factory(database_url)
    runner = agent_runner or _default_agent_runner
    ws_dir = workspaces_dir or Path(".nova_workspaces")
    fetch_github = github_fetcher or get_github_user_and_repos
    clone_repo = repo_cloner or clone_or_update_repo

    app = FastAPI(title="Nova SWE Assistant API", version="0.6.1")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _execute_job(job_id: int, req: JobCreateRequest, github_token: str | None) -> None:
        with session_factory() as db:
            job = db.get(JobRecord, job_id)
            if not job:
                return
            job.status = "running"
            db.commit()

        try:
            effective_req = req
            if req.github_repo and not req.repo_root:
                cloned_path = clone_repo(req.github_repo, ws_dir, github_token)
                effective_req = req.model_copy(update={"repo_root": str(cloned_path)})
                with session_factory() as db:
                    job = db.get(JobRecord, job_id)
                    if job:
                        job.repo_root = req.github_repo
                        db.commit()

            result = runner(effective_req)
            pr_url = ""
            if effective_req.github_repo and result.get("tests_passed"):
                pr_res = create_branch_commit_and_pr(
                    repo_root=Path(effective_req.repo_root),
                    github_repo=effective_req.github_repo,
                    branch_name=f"nova/job-{job_id}",
                    title=f"Nova fix: {effective_req.task[:60]}",
                    body=result.get("final_answer", ""),
                    base_branch=effective_req.base_branch,
                    github_token=github_token,
                    dry_run=effective_req.pr_dry_run,
                )
                pr_url = pr_res.pr_url

            with session_factory() as db:
                job = db.get(JobRecord, job_id)
                if job:
                    job.status = "completed"
                    job.plan = result.get("plan", "")
                    job.tests_passed = bool(result.get("tests_passed", False))
                    job.test_retries = int(result.get("test_retries", 0))
                    job.final_answer = result.get("final_answer", "")
                    job.pr_url = pr_url
                    db.commit()
        except Exception as exc:
            with session_factory() as db:
                job = db.get(JobRecord, job_id)
                if job:
                    job.status = "failed"
                    job.error = str(exc)
                    db.commit()

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/github/repos")
    def list_github_repos(
        x_github_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Verify GitHub PAT (header or env) and list the user's repositories."""
        try:
            return fetch_github(x_github_token)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code,
                detail=f"GitHub API error: {exc.response.text}",
            ) from exc

    @app.post("/jobs", status_code=202)
    def create_job(
        req: JobCreateRequest,
        background_tasks: BackgroundTasks,
        x_github_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        if not req.repo_root and not req.github_repo:
            raise HTTPException(
                status_code=400,
                detail="Provide either github_repo or repo_root.",
            )
        display_repo = req.github_repo or req.repo_root
        with session_factory() as db:
            job = JobRecord(repo_root=display_repo, task=req.task, status="queued")
            db.add(job)
            db.commit()
            db.refresh(job)
            payload = job.to_dict()

        background_tasks.add_task(_execute_job, payload["id"], req, x_github_token)
        return payload

    @app.get("/jobs")
    def list_jobs() -> list[dict[str, Any]]:
        with session_factory() as db:
            jobs = db.query(JobRecord).order_by(JobRecord.id.desc()).all()
            return [j.to_dict() for j in jobs]

    @app.get("/jobs/{job_id}")
    def get_job(job_id: int) -> dict[str, Any]:
        with session_factory() as db:
            job = db.get(JobRecord, job_id)
            if not job:
                raise HTTPException(status_code=404, detail="Job not found")
            return job.to_dict()

    return app


app = create_app()
