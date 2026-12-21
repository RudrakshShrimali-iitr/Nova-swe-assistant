"""GitHub API routes (/github/repos)."""

from __future__ import annotations

from typing import Any, Callable

import httpx
from fastapi import APIRouter, Header, HTTPException


def build_github_router(
    github_fetcher: Callable[[str | None], dict[str, Any]],
) -> APIRouter:
    router = APIRouter(prefix="/github", tags=["github"])

    @router.get("/repos")
    def list_github_repos(
        x_github_token: str | None = Header(default=None),
    ) -> dict[str, Any]:
        """Verify GitHub PAT (header or env) and list the user's repositories."""
        try:
            return github_fetcher(x_github_token)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except httpx.HTTPStatusError as exc:
            raise HTTPException(
                status_code=exc.response.status_code,
                detail=f"GitHub API error: {exc.response.text}",
            ) from exc

    return router
