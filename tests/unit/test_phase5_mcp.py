"""Unit & integration tests for Phase 5 MCP server over stdio."""

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession
from mcp.client.stdio import StdioServerParameters, stdio_client


def test_mcp_server_stdio_list_and_call_tools(tmp_path: Path) -> None:
    (tmp_path / "hello.py").write_text("def greet():\n    return 'hi mcp'\n", encoding="utf-8")

    async def _exercise() -> None:
        server_params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "nova.phase5_mcp_server", "--repo", str(tmp_path), "--sandbox", "local"],
        )
        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()

                tools = await session.list_tools()
                names = {t.name for t in tools.tools}
                assert {"read_file", "write_file", "run_command", "search_code"} <= names

                read_res = await session.call_tool("read_file", {"path": "hello.py"})
                assert "1: def greet():" in read_res.content[0].text

                write_res = await session.call_tool(
                    "write_file",
                    {"path": "created.txt", "content": "mcp wrote this"},
                )
                assert "Successfully wrote" in write_res.content[0].text
                assert (tmp_path / "created.txt").read_text(encoding="utf-8") == "mcp wrote this"

                cmd_res = await session.call_tool(
                    "run_command",
                    {"command": 'python -c "print(42)"'},
                )
                assert "exit_code: 0" in cmd_res.content[0].text
                assert "42" in cmd_res.content[0].text

    asyncio.run(_exercise())
