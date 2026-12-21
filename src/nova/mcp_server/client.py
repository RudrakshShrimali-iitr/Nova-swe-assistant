"""Session-aware MCP client wrapper for Nova LangGraph nodes."""

from __future__ import annotations

import asyncio
import os
import sys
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

    async def _list_tools_async(self) -> list[str]:
        async with stdio_client(self._server_params()) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                return [t.name for t in (await session.list_tools()).tools]

    async def _call_tool_async(self, name: str, arguments: dict[str, Any]) -> str:
        async with stdio_client(self._server_params()) as (r, w):
            async with ClientSession(r, w) as session:
                await session.initialize()
                res = await session.call_tool(name, arguments=arguments)
                if getattr(res, "isError", False):
                    text = res.content[0].text if res.content else "MCP tool error"
                    return f"Error: {text}"
                if res.content:
                    return str(getattr(res.content[0], "text", res.content[0]))
                return ""

    def list_tools(self) -> list[str]:
        return asyncio.run(self._list_tools_async())

    def call_tool(self, name: str, arguments: dict[str, Any]) -> str:
        try:
            return asyncio.run(self._call_tool_async(name, arguments))
        except Exception as exc:
            return f"Error calling MCP tool '{name}': {exc}"
