"""Integration tests for Step 5: Session-aware, role-filtered MCP client inside LangGraph."""

from pathlib import Path
from types import SimpleNamespace

from nova.mcp_server.client import MCPToolClient
from nova.phase3_rag import CodeIndex
from nova.phase4_agent import run_phase4
from nova.phase7_observability import NovaTracer


class _StubEmbedder:
    dense_dim = 4

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([0], [1.0]) for _ in texts]


def test_mcp_per_role_permissions_and_session_isolation(tmp_path: Path) -> None:
    ws1 = tmp_path / "job-1"
    ws2 = tmp_path / "job-2"
    ws1.mkdir()
    ws2.mkdir()
    (ws1 / "secret.txt").write_text("job1-only", encoding="utf-8")
    (ws2 / "secret.txt").write_text("job2-only", encoding="utf-8")

    with (
        MCPToolClient(ws1, role="coder", sandbox_mode="local", job_id="1") as coder1,
        MCPToolClient(ws2, role="coder", sandbox_mode="local", job_id="2") as coder2,
        MCPToolClient(ws1, role="reviewer", sandbox_mode="local", job_id="1") as reviewer,
    ):
        assert set(coder1.list_tools()) == {"read_file", "write_file", "search_code", "run_command"}
        assert set(reviewer.list_tools()) == {"read_file", "search_code", "git_diff"}

        # Each session reads strictly its own workspace
        assert "job1-only" in coder1.call_tool("read_file", {"path": "secret.txt"})
        assert "job2-only" in coder2.call_tool("read_file", {"path": "secret.txt"})

        # Second independent client (reviewer) can read & diff, never write
        assert "job1-only" in reviewer.call_tool("read_file", {"path": "secret.txt"})
        write_attempt = reviewer.call_tool("write_file", {"path": "bad.txt", "content": "x"})
        assert "Unknown tool" in write_attempt or "Error" in write_attempt
        assert not (ws1 / "bad.txt").exists()


def test_langgraph_routes_tools_through_mcp_and_traces_spans(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def ok(): return True\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "import unittest\nfrom calc import ok\n"
        "class T(unittest.TestCase):\n"
        "    def test_ok(self): self.assertTrue(ok())\n",
        encoding="utf-8",
    )

    responses = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="1. Read calc.py", tool_calls=None))]),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="m1",
                                function=SimpleNamespace(name="read_file", arguments='{"path": "calc.py"}'),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Looks good.", tool_calls=None))]),
    ]
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_kw: responses.pop(0)))
    )
    tracer = NovaTracer(trace_file=tmp_path / "mcp_trace.jsonl", job_id="99")
    with MCPToolClient(tmp_path, role="coder", sandbox_mode="local", job_id="99") as mcp_client:
        state = run_phase4(
            client=fake_client,  # type: ignore[arg-type]
            model="fake",
            repo_root=tmp_path,
            task="Check calc.py",
            test_command="python -B -m unittest discover -v",
            sandbox_mode="local",
            code_index=CodeIndex(embedder=_StubEmbedder(), qdrant_url=""),
            max_review_rounds=0,
            tracer=tracer,
            mcp_client=mcp_client,
            verbose=False,
        )

    assert state["tests_passed"] is True
    mcp_spans = [s for s in tracer.spans if s["name"] == "mcp.tool.read_file"]
    assert len(mcp_spans) == 1
    assert mcp_spans[0]["transport"] == "mcp"
