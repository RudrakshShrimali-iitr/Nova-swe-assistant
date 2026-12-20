"""Phase 6: GitHub account connection, repo listing/cloning, and PR automation."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class PRResult:
    """Result of creating a branch, committing, and opening a GitHub PR."""

    branch: str
    committed: bool
    pr_url: str
    dry_run: bool


def _redact_token(text: str, token: str | None) -> str:
    if token and token in text:
        return text.replace(token, "***")
    return text


def _run_git(
    repo_root: Path,
    args: list[str],
    token: str | None = None,
) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        detail = _redact_token((exc.stderr or exc.stdout or str(exc)).strip(), token)
        raise RuntimeError(f"git {args[0]} failed (exit {exc.returncode}): {detail}") from None


def resolve_github_token(explicit_token: str | None = None) -> str:
    """Return explicit token or GITHUB_TOKEN from env, or raise if missing."""
    token = (explicit_token or os.getenv("GITHUB_TOKEN", "")).strip()
    if not token:
        raise RuntimeError(
            "GitHub token is required. Connect your GitHub PAT in the UI or set GITHUB_TOKEN."
        )
    return token


def get_github_user_and_repos(
    github_token: str | None = None,
    limit: int = 30,
) -> dict[str, Any]:
    """Fetch the authenticated GitHub user and their recently updated repositories."""
    token = resolve_github_token(github_token)
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    with httpx.Client(timeout=15.0) as client:
        user_resp = client.get("https://api.github.com/user", headers=headers)
        user_resp.raise_for_status()
        user_data = user_resp.json()

        repos_resp = client.get(
            "https://api.github.com/user/repos",
            headers=headers,
            params={"sort": "updated", "per_page": limit, "affiliation": "owner,collaborator"},
        )
        repos_resp.raise_for_status()
        repos_data = repos_resp.json()

    return {
        "user": {
            "login": user_data.get("login", ""),
            "avatar_url": user_data.get("avatar_url", ""),
            "html_url": user_data.get("html_url", ""),
        },
        "repos": [
            {
                "full_name": r["full_name"],
                "default_branch": r.get("default_branch", "main"),
                "private": bool(r.get("private", False)),
                "description": r.get("description") or "",
                "html_url": r.get("html_url", ""),
            }
            for r in repos_data
        ],
    }


def clone_or_update_repo(
    github_repo: str,
    workspaces_dir: Path,
    github_token: str | None = None,
) -> Path:
    """Clone `owner/repo` into workspaces_dir (or pull latest if already cloned)."""
    workspaces_dir.mkdir(parents=True, exist_ok=True)
    safe_name = github_repo.replace("/", "__")
    target = (workspaces_dir / safe_name).resolve()

    token = (github_token or os.getenv("GITHUB_TOKEN", "")).strip()
    if token:
        auth_url = f"https://x-access-token:{token}@github.com/{github_repo}.git"
    else:
        auth_url = f"https://github.com/{github_repo}.git"

    if (target / ".git").exists():
        _run_git(target, ["fetch", auth_url], token=token)
        _run_git(target, ["reset", "--hard", "FETCH_HEAD"], token=token)
    else:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            subprocess.run(
                ["git", "clone", auth_url, str(target)],
                capture_output=True,
                text=True,
                check=True,
                env=env,
            )
        except subprocess.CalledProcessError as exc:
            detail = _redact_token((exc.stderr or exc.stdout or str(exc)).strip(), token)
            raise RuntimeError(f"git clone failed (exit {exc.returncode}): {detail}") from None
        # Strip token from stored origin remote so credentials never sit on disk
        _run_git(target, ["remote", "set-url", "origin", f"https://github.com/{github_repo}.git"])

    return target


def create_branch_commit_and_pr(
    repo_root: Path,
    github_repo: str,
    branch_name: str,
    title: str,
    body: str,
    base_branch: str = "main",
    github_token: str | None = None,
    dry_run: bool = False,
) -> PRResult:
    """Create a branch, commit staged changes, push, and open a GitHub PR.

    When dry_run=True, creates the local branch and commit (if dirty) without
    pushing or calling the GitHub API—useful for safe local verification.
    """
    root = repo_root.resolve()
    _run_git(root, ["checkout", "-B", branch_name])
    _run_git(root, ["add", "-A"])

    status = _run_git(root, ["status", "--porcelain"]).stdout.strip()
    committed = False
    if status:
        _run_git(root, ["commit", "-m", title])
        committed = True

    if dry_run:
        return PRResult(
            branch=branch_name,
            committed=committed,
            pr_url=f"https://github.com/{github_repo}/pull/dry-run-{branch_name}",
            dry_run=True,
        )

    token = resolve_github_token(github_token)
    push_url = f"https://x-access-token:{token}@github.com/{github_repo}.git"
    _run_git(root, ["push", "-u", push_url, branch_name], token=token)

    resp = httpx.post(
        f"https://api.github.com/repos/{github_repo}/pulls",
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        },
        json={
            "title": title,
            "body": body,
            "head": branch_name,
            "base": base_branch,
        },
        timeout=20.0,
    )
    resp.raise_for_status()
    return PRResult(
        branch=branch_name,
        committed=committed,
        pr_url=resp.json()["html_url"],
        dry_run=False,
    )
