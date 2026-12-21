"""Phase 6: GitHub account connection, safe isolated cloning, and PR automation."""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx


@dataclass(frozen=True)
class PRResult:
    branch: str
    committed: bool
    pr_url: str
    dry_run: bool


def _redact_token(text: str, token: str | None) -> str:
    return text.replace(token, "***") if token and token in text else text


def _git_env(ceiling_dir: Path | None = None) -> dict[str, str]:
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if ceiling_dir is not None:
        env["GIT_CEILING_DIRECTORIES"] = str(ceiling_dir.resolve())
    return env


def _run_git(
    repo_root: Path,
    args: list[str],
    token: str | None = None,
    ceiling_dir: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    env = _git_env(ceiling_dir=ceiling_dir)
    try:
        return subprocess.run(
            ["git", *args],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        detail = _redact_token((exc.stderr or exc.stdout or str(exc)).strip(), token)
        raise RuntimeError(f"git {args[0]} failed (exit {exc.returncode}): {detail}") from None


def _verify_own_git_root(repo_root: Path) -> None:
    """Refuse to run mutating git commands if repo_root resolves to a parent repo."""
    root = repo_root.resolve()
    if not (root / ".git").exists():
        raise RuntimeError(f"Refusing git operation: '{root}' does not have its own .git directory.")
    top = Path(
        _run_git(root, ["rev-parse", "--show-toplevel"], ceiling_dir=root.parent).stdout.strip()
    ).resolve()
    if top != root:
        raise RuntimeError(
            f"Refusing git operation: resolved repo '{top}' does not match '{root}'."
        )


def resolve_github_token(explicit_token: str | None = None) -> str:
    token = (explicit_token or os.getenv("GITHUB_TOKEN", "")).strip()
    if not token:
        raise RuntimeError("GitHub token is required. Connect your GitHub PAT in the UI or set GITHUB_TOKEN.")
    return token


def get_github_user_and_repos(github_token: str | None = None, limit: int = 30) -> dict[str, Any]:
    token = resolve_github_token(github_token)
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"}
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


def _force_remove_tree(path: Path) -> None:
    """Remove a directory tree on Windows even when .git packfiles are read-only."""
    def _on_error(func, p, _exc):
        os.chmod(p, stat.S_IWRITE)
        func(p)

    if path.exists():
        shutil.rmtree(path, onerror=_on_error)


def clone_or_update_repo(
    github_repo: str,
    workspaces_dir: Path,
    github_token: str | None = None,
) -> Path:
    """Clone `owner/repo` cleanly into workspaces_dir without ever touching a parent .git."""
    ws = workspaces_dir.resolve()
    ws.mkdir(parents=True, exist_ok=True)
    target = (ws / github_repo.replace("/", "__")).resolve()

    if target.exists():
        _force_remove_tree(target)

    token = (github_token or os.getenv("GITHUB_TOKEN", "")).strip()
    auth_url = (
        f"https://x-access-token:{token}@github.com/{github_repo}.git"
        if token
        else f"https://github.com/{github_repo}.git"
    )
    env = _git_env(ceiling_dir=ws)
    try:
        subprocess.run(
            ["git", "clone", auth_url, str(target)],
            cwd=str(ws),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
            env=env,
        )
    except subprocess.CalledProcessError as exc:
        detail = _redact_token((exc.stderr or exc.stdout or str(exc)).strip(), token)
        raise RuntimeError(f"git clone failed (exit {exc.returncode}): {detail}") from None

    _verify_own_git_root(target)
    _run_git(
        target,
        ["remote", "set-url", "origin", f"https://github.com/{github_repo}.git"],
        ceiling_dir=target.parent,
    )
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
    root = repo_root.resolve()
    _verify_own_git_root(root)
    ceiling = root.parent

    _run_git(root, ["checkout", "-B", branch_name], ceiling_dir=ceiling)
    _run_git(root, ["add", "-A"], ceiling_dir=ceiling)
    committed = False
    if _run_git(root, ["status", "--porcelain"], ceiling_dir=ceiling).stdout.strip():
        _run_git(root, ["commit", "-m", title], ceiling_dir=ceiling)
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
    _run_git(root, ["push", "-u", push_url, branch_name], token=token, ceiling_dir=ceiling)
    resp = httpx.post(
        f"https://api.github.com/repos/{github_repo}/pulls",
        headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json"},
        json={"title": title, "body": body, "head": branch_name, "base": base_branch},
        timeout=20.0,
    )
    resp.raise_for_status()
    return PRResult(
        branch=branch_name,
        committed=committed,
        pr_url=resp.json()["html_url"],
        dry_run=False,
    )
