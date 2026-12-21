"""Step 5: Session-aware, role-filtered MCP Server (stdio JSON-RPC).

Per-role tool permissions:
- coder:    read_file, write_file, search_code, run_command
- reviewer: read_file, search_code, git_diff  (read-only, no write/exec)
"""

from __future__ import annotations

import argparse
import asyncio
import os
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
try:
    from mcp.server.fastmcp import FastMCP as MCPServer
except ImportError:
    from mcp.server.mcpserver import MCPServer

from nova.agents.reviewer import get_git_diff
from nova.phase1_agent import read_file as _read_file
from nova.phase2_langgraph import write_file as _write_file
from nova.phase3_rag import CodeIndex, format_search_results
from nova.phase4_sandbox import create_sandbox

ROLE_TOOLS: dict[str, set[str]] = {
    "coder": {"read_file", "write_file", "search_code", "run_command"},
    "reviewer": {"read_file", "search_code", "git_diff"},
    "all": {"read_file", "write_file", "search_code", "run_command", "git_diff"},
}


def create_nova_mcp_server(
    repo_root: Path,
    sandbox_mode: str = "auto",
    role: str = "all",
    job_id: str | None = None,
):
    """Create a session-aware MCPServer bound to a single job's workspace & role."""
    root = repo_root.resolve()
    active_role = role.lower().strip()
    if active_role not in ROLE_TOOLS:
        raise ValueError(f"Unknown MCP role '{role}'. Expected one of {sorted(ROLE_TOOLS)}.")
    allowed = ROLE_TOOLS[active_role]
    active_job_id = job_id or os.getenv("NOVA_JOB_ID", "default")

    sandbox = create_sandbox(repo_root=root, mode=sandbox_mode)
    index_holder: dict[str, CodeIndex | None] = {"index": None}
    mcp = MCPServer(f"nova-tools-{active_role}-{active_job_id}")

    if "read_file" in allowed:
        @mcp.tool()
        def read_file(
            path: str,
            start_line: int | None = None,
            end_line: int | None = None,
        ) -> str:
            """Read a UTF-8 file inside the job workspace, optionally by 1-based line range."""
            return _read_file(root, path=path, start_line=start_line, end_line=end_line)

    if "write_file" in allowed:
        @mcp.tool()
        def write_file(path: str, content: str) -> str:
            """Write or overwrite a UTF-8 file inside the job workspace."""
            return _write_file(root, path=path, content=content)

    if "run_command" in allowed:
        @mcp.tool()
        def run_command(command: str) -> str:
            """Run a shell command inside this job's isolated sandbox."""
            return sandbox.run(command).format()

    if "search_code" in allowed:
        @mcp.tool()
        def search_code(query: str, limit: int = 3) -> str:
            """Search repository code chunks using Tree-sitter + Qdrant hybrid search."""
            if index_holder["index"] is None:
                idx = CodeIndex()
                idx.index_repository(root)
                index_holder["index"] = idx
            return format_search_results(index_holder["index"].search(query=query, limit=limit))

    if "git_diff" in allowed:
        @mcp.tool()
        def git_diff() -> str:
            """Return the current unified git diff inside the job workspace (read-only)."""
            return get_git_diff(root) or "(no diff)"

    return mcp


async def run_client_demo(repo_root: Path, role: str = "coder") -> None:
    params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "nova.phase5_mcp_server", "--repo", str(repo_root), "--role", role],
    )
    async with stdio_client(params) as (r, w):
        async with ClientSession(r, w) as session:
            await session.initialize()
            print(f"MCP Server Tools ({role}):", [t.name for t in (await session.list_tools()).tools])


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 5: Session-Aware MCP Server")
    parser.add_argument("--repo", default="sample_repo")
    parser.add_argument("--sandbox", choices=["auto", "docker", "local"], default="auto")
    parser.add_argument("--role", choices=sorted(ROLE_TOOLS.keys()), default=os.getenv("NOVA_MCP_ROLE", "all"))
    parser.add_argument("--job-id", default=os.getenv("NOVA_JOB_ID", "default"))
    parser.add_argument("--client-demo", action="store_true")
    args = parser.parse_args()
    if args.client_demo:
        asyncio.run(run_client_demo(Path(args.repo).resolve(), role=args.role))
        return
    create_nova_mcp_server(
        Path(args.repo).resolve(),
        sandbox_mode=args.sandbox,
        role=args.role,
        job_id=args.job_id,
    ).run(transport="stdio")


if __name__ == "__main__":
    main()
