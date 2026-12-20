"""Phase 5: Wrap Nova's tools as a standard MCP Server (Model Context Protocol).

Exposes 4 tools over stdio JSON-RPC using `mcp.server.mcpserver.MCPServer`:
- read_file(path, start_line, end_line)
- write_file(path, content)
- run_command(command)       -> runs inside Phase 4 Sandbox
- search_code(query, limit)  -> runs Phase 3 Tree-sitter + Qdrant hybrid RAG (lazy-indexed)
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client
from mcp.server.mcpserver import MCPServer

from nova.phase1_agent import read_file as _read_file
from nova.phase2_langgraph import write_file as _write_file
from nova.phase3_rag import CodeIndex, format_search_results
from nova.phase4_sandbox import create_sandbox


def create_nova_mcp_server(
    repo_root: Path,
    sandbox_mode: str = "auto",
) -> MCPServer:
    """Create and configure an MCPServer bound to repo_root."""
    root = repo_root.resolve()
    sandbox = create_sandbox(repo_root=root, mode=sandbox_mode)
    index_holder: dict[str, CodeIndex | None] = {"index": None}

    mcp = MCPServer("nova-tools")

    @mcp.tool()
    def read_file(
        path: str,
        start_line: int | None = None,
        end_line: int | None = None,
    ) -> str:
        """Read a UTF-8 file inside the repository, optionally by 1-based line range."""
        return _read_file(root, path=path, start_line=start_line, end_line=end_line)

    @mcp.tool()
    def write_file(path: str, content: str) -> str:
        """Write or overwrite a UTF-8 file inside the repository."""
        return _write_file(root, path=path, content=content)

    @mcp.tool()
    def run_command(command: str) -> str:
        """Run a shell command inside Nova's isolated sandbox."""
        return sandbox.run(command).format()

    @mcp.tool()
    def search_code(query: str, limit: int = 3) -> str:
        """Search repository functions/classes using Tree-sitter + Qdrant hybrid search."""
        if index_holder["index"] is None:
            idx = CodeIndex()
            idx.index_repository(root)
            index_holder["index"] = idx
        hits = index_holder["index"].search(query=query, limit=limit)
        return format_search_results(hits)

    return mcp


async def run_client_demo(repo_root: Path) -> None:
    """Spawn the MCP server over stdio, list its tools, and invoke read_file."""
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["-m", "nova.phase5_mcp_server", "--repo", str(repo_root)],
    )
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_resp = await session.list_tools()
            print("MCP Server Tools:", [t.name for t in tools_resp.tools])

            res = await session.call_tool(
                "read_file",
                arguments={"path": "calculator.py", "start_line": 1, "end_line": 10},
            )
            text = res.content[0].text if res.content else "(no content)"
            print("\nMCP call_tool('read_file') output:\n" + text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 5: MCP Server (stdio)")
    parser.add_argument("--repo", default="sample_repo", help="Repository root to expose")
    parser.add_argument(
        "--sandbox",
        choices=["auto", "docker", "local"],
        default="auto",
        help="Sandbox backend for run_command",
    )
    parser.add_argument(
        "--client-demo",
        action="store_true",
        help="Run a local MCP client that spawns the server and tests tool calls over stdio",
    )
    args = parser.parse_args()

    repo = Path(args.repo).resolve()
    if args.client_demo:
        asyncio.run(run_client_demo(repo))
        return

    server = create_nova_mcp_server(repo_root=repo, sandbox_mode=args.sandbox)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
