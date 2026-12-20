"""Unit tests for Phase 2 LangGraph (Planner -> Coder <-> Tools)."""

from pathlib import Path
from types import SimpleNamespace

from nova.phase2_langgraph import run_phase2, write_file


def test_write_file_creates_and_blocks_traversal(tmp_path: Path) -> None:
    ok = write_file(tmp_path, "sub/hello.py", "print('hi')\n")
    assert "Successfully wrote" in ok
    assert (tmp_path / "sub" / "hello.py").read_text(encoding="utf-8") == "print('hi')\n"

    blocked = write_file(tmp_path, "../escape.py", "bad")
    assert "Access denied" in blocked


def _fake_response(content: str = "", tool_calls: list | None = None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_phase2_planner_coder_tools_flow(tmp_path: Path) -> None:
    responses = [
        # 1. Planner response
        _fake_response(content="1. Write greeting.txt\n2. Confirm file exists."),
        # 2. Coder asks to write_file
        _fake_response(
            tool_calls=[
                _fake_tool_call(
                    "tc1",
                    "write_file",
                    '{"path": "greeting.txt", "content": "hello langgraph"}',
                )
            ]
        ),
        # 3. Coder finishes after tool output
        _fake_response(content="Created greeting.txt as planned."),
    ]

    class FakeCompletions:
        def create(self, **kwargs):
            return responses.pop(0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    state = run_phase2(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Create greeting.txt",
        max_iterations=5,
        verbose=False,
    )

    assert "1. Write greeting.txt" in state["plan"]
    assert (tmp_path / "greeting.txt").read_text(encoding="utf-8") == "hello langgraph"
    assert state["final_answer"] == "Created greeting.txt as planned."
    assert state["iteration"] == 2


def test_phase2_respects_max_iterations(tmp_path: Path) -> None:
    responses = [
        _fake_response(content="1. Keep checking."),
    ]

    class LoopingCompletions:
        def create(self, **kwargs):
            if responses:
                return responses.pop(0)
            return _fake_response(
                tool_calls=[_fake_tool_call("tc1", "run_command", '{"command": "echo loop"}')]
            )

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=LoopingCompletions()))
    state = run_phase2(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Loop test",
        max_iterations=2,
        verbose=False,
    )

    assert state["iteration"] == 2
    assert "max_iterations (2)" in state["final_answer"]
