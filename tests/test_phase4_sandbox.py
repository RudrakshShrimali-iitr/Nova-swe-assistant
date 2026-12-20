"""Unit tests for Phase 4 sandboxes and autonomous test-debug loop."""

from pathlib import Path
from types import SimpleNamespace

from nova.phase3_rag import CodeIndex
from nova.phase4_agent import run_phase4
from nova.phase4_sandbox import DockerSandbox, LocalSandbox


class _TinyEmbedder:
    dense_dim = 4

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([0], [1.0]) for _ in texts]


def test_local_sandbox_strips_secret_env_vars(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("NOVA_API_KEY", "super_secret_key")
    monkeypatch.setenv("GITHUB_TOKEN", "ghp_secret")
    monkeypatch.setenv("SAFE_VAR", "visible")

    sandbox = LocalSandbox(tmp_path)
    res = sandbox.run(
        'python -c "import os; print(os.getenv(\'NOVA_API_KEY\'), os.getenv(\'GITHUB_TOKEN\'), os.getenv(\'SAFE_VAR\'))"'
    )
    assert res.exit_code == 0
    assert "super_secret_key" not in res.stdout
    assert "ghp_secret" not in res.stdout
    assert "None None visible" in res.stdout


def test_docker_sandbox_builds_locked_down_command(tmp_path: Path) -> None:
    sandbox = DockerSandbox(tmp_path, image="nova-sandbox:latest", memory_limit="512m", cpus="1.0")
    args = sandbox.build_docker_args("pytest -q")

    assert args[:4] == ["docker", "run", "--rm", "--network"]
    assert "none" in args
    assert "--memory" in args and "512m" in args
    assert "--cpus" in args and "1.0" in args
    assert args[-3:] == ["sh", "-c", "pytest -q"]


def _fake_response(content: str = "", tool_calls: list | None = None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_phase4_test_debug_loop_fixes_failing_test(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\n"
        "class T(unittest.TestCase):\n"
        "    def test_add(self): self.assertEqual(add(2, 3), 5)\n",
        encoding="utf-8",
    )

    responses = [
        # 1. Planner
        _fake_response(content="1. Fix add() in calc.py."),
        # 2. Coder finishes prematurely without fixing -> tester catches failure!
        _fake_response(content="Done."),
        # 3. After tester routes back to coder, coder writes the fix
        _fake_response(
            tool_calls=[
                _fake_tool_call(
                    "w1",
                    "write_file",
                    '{"path": "calc.py", "content": "def add(a, b):\\n    return a + b\\n"}',
                )
            ]
        ),
        # 4. Coder finishes -> tester runs again and passes!
        _fake_response(content="Fixed add()."),
    ]

    class FakeCompletions:
        def create(self, **kwargs):
            return responses.pop(0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    index = CodeIndex(embedder=_TinyEmbedder())
    state = run_phase4(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Fix add()",
        test_command="python -B -m unittest discover -v",
        sandbox_mode="local",
        code_index=index,
        max_iterations=8,
        max_test_retries=3,
        verbose=False,
    )

    assert state["tests_passed"] is True
    assert state["test_retries"] == 1
    assert "Verified:" in state["final_answer"]


def test_phase4_stops_at_max_test_retries(tmp_path: Path) -> None:
    (tmp_path / "test_fail.py").write_text(
        "import unittest\nclass T(unittest.TestCase):\n"
        "    def test_fail(self): self.fail('boom')\n",
        encoding="utf-8",
    )

    responses = [_fake_response(content="1. Try fixing.")]

    class AlwaysDoneCompletions:
        def create(self, **kwargs):
            if responses:
                return responses.pop(0)
            return _fake_response(content="I think it works.")

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=AlwaysDoneCompletions()))
    index = CodeIndex(embedder=_TinyEmbedder())
    state = run_phase4(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Fix test",
        test_command="python -B -m unittest discover -v",
        sandbox_mode="local",
        code_index=index,
        max_iterations=10,
        max_test_retries=2,
        verbose=False,
    )

    assert state["tests_passed"] is False
    assert state["test_retries"] == 2
    assert "still failing after 2 retry attempt(s)" in state["final_answer"]
