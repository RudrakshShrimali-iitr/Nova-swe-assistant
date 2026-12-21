"""API authentication & input-validation helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Callable

import httpx
from fastapi import HTTPException

_USER_CACHE: dict[str, str] = {}


def extract_bearer_or_pat(
    x_github_token: str | None,
    authorization: str | None = None,
) -> str | None:
    if x_github_token and x_github_token.strip():
        return x_github_token.strip()
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip()
    return None


def resolve_user_login(
    token: str | None,
    github_fetcher: Callable[[str | None], dict[str, Any]],
    require_auth: bool,
) -> str:
    """Resolve GitHub login from token (cached by SHA-256 hash). Raises 401 when required."""
    if not token:
        if require_auth:
            raise HTTPException(status_code=401, detail="Authentication required.")
        return ""

    digest = hashlib.sha256(token.encode("utf-8")).hexdigest()
    if digest in _USER_CACHE:
        return _USER_CACHE[digest]

    try:
        data = github_fetcher(token)
        login = str(data.get("user", {}).get("login", ""))
    except (RuntimeError, httpx.HTTPError) as exc:
        if require_auth:
            raise HTTPException(
                status_code=401 if isinstance(exc, httpx.HTTPStatusError) else 503,
                detail="Invalid GitHub token." if isinstance(exc, httpx.HTTPStatusError) else "Cannot reach GitHub to verify token.",
            ) from exc
        return ""

    if not login and require_auth:
        raise HTTPException(status_code=401, detail="Unable to verify GitHub user.")
    if login:
        _USER_CACHE[digest] = login
    return login


def validate_repo_input(
    repo_root: str,
    github_repo: str | None,
    allow_local_repo: bool,
    workspace_allowlist: Path | None = None,
) -> None:
    """Validate repo_root / github_repo to block arbitrary host-path access."""
    if not repo_root and not github_repo:
        raise HTTPException(status_code=400, detail="Provide either github_repo or repo_root.")

    if repo_root and not allow_local_repo:
        raise HTTPException(
            status_code=400,
            detail="Local repo_root is disabled in this environment; select a GitHub repository.",
        )

    if repo_root and workspace_allowlist is not None:
        base = workspace_allowlist.resolve()
        candidate = (base / repo_root).resolve() if not Path(repo_root).is_absolute() else Path(repo_root).resolve()
        if candidate != base and base not in candidate.parents:
            raise HTTPException(
                status_code=400,
                detail="repo_root must reside inside the allowed workspace directory.",
            )
