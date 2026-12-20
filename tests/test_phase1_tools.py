"""Unit tests for Phase 1 tools and raw agent loop."""

from pathlib import Path
from types import SimpleNamespace

from nova.phase1_agent import dispatch_tool, read_file, run_agent, run_command


def test_read_file_line_range(tmp_path: Path) -> None:
    target = tmp_path / "hello.txt"
    target.write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")

    out = read_file(tmp_path, "hello.txt", start_line=2, end_line=3)
    assert out == "2: line2\n3: line3"


def test_read_file_blocks_path_traversal(tmp_path: Path) -> None:
    out = read_file(tmp_path, "../secret.txt")
    assert "Access denied" in out


def test_run_command_captures_output(tmp_path: Path) -> None:
    out = run_command(tmp_path, 'python -c "print(123)"')
    assert "exit_code: 0" in out
    assert "123" in out


def test_run_command_timeout(tmp_path: Path) -> None:
    out = run_command(tmp_path, 'python -c "import time; time.sleep(2)"', timeout=1)
    assert "timed out" in out


def test_dispatch_unknown_tool(tmp_path: Path) -> None:
    out = dispatch_tool(tmp_path, "nonexistent", "{}")
    assert "Unknown tool" in out


def _fake_response(content: str = "", tool_calls: list | None = None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_run_agent_executes_tool_then_finishes(tmp_path: Path) -> None:
    (tmp_path / "note.txt").write_text("hello nova", encoding="utf-8")

    responses = [
        _fake_response(
            tool_calls=[_fake_tool_call("c1", "read_file", '{"path": "note.txt"}')]
        ),
        _fake_response(content="The file says: hello nova"),
    ]
    recorded_messages: list = []

    class FakeCompletions:
        def create(self, **kwargs):
            recorded_messages.append(list(kwargs["messages"]))
            return responses.pop(0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    result = run_agent(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Read note.txt",
        max_iterations=5,
        verbose=False,
    )

    assert result == "The file says: hello nova"
    assert len(recorded_messages) == 2
    assert any(
        m.get("role") == "tool" and "1: hello nova" in m.get("content", "")
        for m in recorded_messages[1]
    )


def test_run_agent_respects_max_iterations(tmp_path: Path) -> None:
    class InfiniteToolCompletions:
        def create(self, **kwargs):
            return _fake_response(
                tool_calls=[_fake_tool_call("c1", "run_command", '{"command": "echo hi"}')]
            )

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(completions=InfiniteToolCompletions())
    )
    result = run_agent(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Loop forever",
        max_iterations=3,
        verbose=False,
    )

    assert "max_iterations (3)" in result
