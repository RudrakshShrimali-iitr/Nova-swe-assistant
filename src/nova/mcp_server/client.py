"""Session-aware persistent MCP client wrapper for Nova LangGraph nodes.

Keeps a single stdio MCP server subprocess alive per job (instead of cold-spawning
Python on every tool call), cutting per-tool overhead from ~13s to ~0.05s.
"""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from pathlib import Path
from typing import Any

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


class MCPToolClient:
    """Calls Nova's stdio MCP server scoped to a single job_id, workspace, & role."""

    def __init__(
        self,
        repo_root: Path,
        role: str = "coder",
        sandbox_mode: str = "auto",
        job_id: str | int = "default",
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.role = role
        self.sandbox_mode = sandbox_mode
        self.job_id = str(job_id)

        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: ClientSession | None = None
        self._ready = threading.Event()
        self._stop_event: asyncio.Event | None = None
        self._start_error: BaseException | None = None

    def _server_params(self) -> StdioServerParameters:
        env = {
            **os.environ,
            "NOVA_JOB_ID": self.job_id,
            "NOVA_MCP_ROLE": self.role,
            "NOVA_SANDBOX_MODE": self.sandbox_mode,
        }
        return StdioServerParameters(
            command=sys.executable,
            args=[
                "-m",
                "nova.phase5_mcp_server",
                "--repo",
                str(self.repo_root),
                "--role",
                self.role,
                "--sandbox",
                self.sandbox_mode,
                "--job-id",
                self.job_id,
            ],
            env=env,
        )

    def _run_loop(self) -> None:
        async def _lifecycle() -> None:
            self._stop_event = asyncio.Event()
            try:
                async with stdio_client(self._server_params()) as (r, w):
                    async with ClientSession(r, w) as session:
                        await session.initialize()
                        self._session = session
                        self._ready.set()
                        await self._stop_event.wait()
            except BaseException as exc:
                self._start_error = exc
                self._ready.set()
            finally:
                self._session = None

        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(_lifecycle())
        finally:
            loop.close()
            self._loop = None

    def start(self, timeout: float = 60.0) -> None:
        with self._lock:
            if self._session is not None:
                return
            self._ready.clear()
            self._start_error = None
            self._thread = threading.Thread(
                target=self._run_loop,
                name=f"nova-mcp-{self.role}-{self.job_id}",
                daemon=True,
            )
            self._thread.start()

        if not self._ready.wait(timeout=timeout):
            raise TimeoutError(f"MCP server ({self.role}) did not start within {timeout}s.")
        if self._start_error is not None:
            raise RuntimeError(f"MCP server failed to start: {self._start_error}") from self._start_error

    def _ensure_session(self) -> tuple[asyncio.AbstractEventLoop, ClientSession]:
        if self._session is None or self._loop is None:
            self.start()
        assert self._loop is not None and self._session is not None
        return self._loop, self._session

    def list_tools(self) -> list[str]:
        loop, session = self._ensure_session()

        async def _list() -> list[str]:
            return [t.name for t in (await session.list_tools()).tools]

        return asyncio.run_coroutine_threadsafe(_list(), loop).result(timeout=30.0)

    def call_tool(self, name: str, arguments: dict[str, Any], timeout: float = 60.0) -> str:
        try:
            loop, session = self._ensure_session()

            async def _call() -> str:
                res = await session.call_tool(name, arguments=arguments)
                if getattr(res, "isError", False):
                    text = res.content[0].text if res.content else "MCP tool error"
                    return f"Error: {text}"
                if res.content:
                    return str(getattr(res.content[0], "text", res.content[0]))
                return ""

            return asyncio.run_coroutine_threadsafe(_call(), loop).result(timeout=timeout)
        except Exception as exc:
            return f"Error calling MCP tool '{name}': {exc}"

    def close(self, timeout: float = 10.0) -> None:
        with self._lock:
            loop = self._loop
            stop_event = self._stop_event
            thread = self._thread
            self._thread = None

        if loop is not None and stop_event is not None and loop.is_running():
            loop.call_soon_threadsafe(stop_event.set)
        if thread is not None:
            thread.join(timeout=timeout)

    def __enter__(self) -> MCPToolClient:
        self.start()
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
