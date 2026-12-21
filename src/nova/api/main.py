"""FastAPI application entrypoint with bounded JobQueue, auth, CORS, & recovery."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from nova.agents.graph import run_nova
from nova.api.routes.github import build_github_router
from nova.api.routes.jobs import build_jobs_router
from nova.api.schemas import JobCreateRequest
from nova.config import build_client_from_env, get_settings
from nova.db.session import create_session_factory
from nova.integrations.github_client import (
    clone_or_update_repo,
    get_github_user_and_repos,
)
from nova.queue.tasks import JobQueue, recover_stale_jobs


def _default_agent_runner(
    req: JobCreateRequest,
    on_event: Callable[[str, str, dict[str, Any] | None], None] | None = None,
    job_id: int | None = None,
) -> dict[str, Any]:
    from nova.integrations.llm import LiteLLMChatAdapter
    from nova.mcp_server.client import MCPToolClient
    from nova.observability.tracing import NovaTracer
    from nova.rag.indexer import collection_name_for_repo
    from nova.rag.search import CodeIndex

    settings = get_settings()
    tracer = NovaTracer(job_id=job_id)
    client = LiteLLMChatAdapter(
        fallbacks=settings.fallback_models,
        tracer=tracer,
        api_key=settings.nova_api_key,
        base_url=settings.nova_base_url,
        max_cost_usd=settings.max_job_cost_usd,
    )
    repo_key = req.github_repo or Path(req.repo_root).name
    collection = collection_name_for_repo(repo_key, req.base_branch or "main")
    code_index = CodeIndex(collection_name=collection)
    mcp_client = MCPToolClient(
        repo_root=Path(req.repo_root),
        role="coder",
        sandbox_mode=req.sandbox_mode,
        job_id=job_id or "default",
    )
    try:
        state = run_nova(
            client=client,  # type: ignore[arg-type]
            model=settings.nova_model,
            repo_root=Path(req.repo_root),
            task=req.task,
            test_command=req.test_command,
            sandbox_mode=req.sandbox_mode,
            code_index=code_index,
            verbose=True,
            on_event=on_event,
            planner_model=settings.resolved_planner_model,
            coder_model=settings.resolved_coder_model,
            reviewer_model=settings.resolved_reviewer_model,
            tracer=tracer,
            mcp_client=mcp_client,
        )
    finally:
        mcp_client.close()
    out = dict(state)
    out["cost_usd"] = round(tracer.total_cost_usd, 6)
    return out


def create_app(
    database_url: str | None = None,
    agent_runner: Callable[[JobCreateRequest], dict[str, Any]] | None = None,
    workspaces_dir: Path | None = None,
    github_fetcher: Callable[[str | None], dict[str, Any]] | None = None,
    repo_cloner: Callable[[str, Path, str | None], Path] | None = None,
    max_concurrency: int | None = None,
    job_timeout_sec: int | None = None,
    require_auth: bool | None = None,
    allow_local_repo: bool | None = None,
    allowed_origins: list[str] | None = None,
    workspace_allowlist: Path | None = None,
) -> FastAPI:
    """Create and configure the Nova FastAPI application."""
    settings = get_settings()
    session_factory = create_session_factory(database_url)
    runner = agent_runner or _default_agent_runner
    ws_dir = workspaces_dir or Path(".nova_workspaces")
    fetch_github = github_fetcher or get_github_user_and_repos
    clone_repo = repo_cloner or clone_or_update_repo
    auth_required = settings.require_auth if require_auth is None else require_auth
    local_allowed = settings.allow_local_repo if allow_local_repo is None else allow_local_repo
    origins = settings.allowed_origins if allowed_origins is None else allowed_origins

    job_queue = JobQueue(
        session_factory=session_factory,
        runner=runner,
        ws_dir=ws_dir,
        clone_repo=clone_repo,
        max_concurrency=max_concurrency,
        job_timeout_sec=job_timeout_sec,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        recover_stale_jobs(session_factory)
        yield
        job_queue.shutdown(wait=True)

    app = FastAPI(title="Nova SWE Assistant API", version="0.9.0", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "queue_mode": job_queue.mode,
            "require_auth": auth_required,
        }

    app.include_router(build_github_router(fetch_github))
    app.include_router(
        build_jobs_router(
            session_factory=session_factory,
            job_queue=job_queue,
            github_fetcher=fetch_github,
            require_auth=auth_required,
            allow_local_repo=local_allowed,
            workspace_allowlist=workspace_allowlist,
        )
    )
    return app


app = create_app()
