"""Pydantic request/response schemas for Nova API."""

from __future__ import annotations

from pydantic import BaseModel


class JobCreateRequest(BaseModel):
    repo_root: str = ""
    task: str
    test_command: str = "python -B -m unittest discover -v"
    sandbox_mode: str = "auto"
    github_repo: str | None = None
    base_branch: str = "main"
    pr_dry_run: bool = True
