"""Unit tests for Step 4: Reviewer node, mechanical checks, & max_review_rounds cap."""

from pathlib import Path
from types import SimpleNamespace

from nova.agents.reviewer import format_review_for_pr, run_mechanical_checks, run_review
from nova.phase3_rag import CodeIndex
from nova.phase4_agent import run_phase4


class _StubEmbedder:
    dense_dim = 4

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([0], [1.0]) for _ in texts]


def test_mechanical_checks_flag_weakened_tests_secrets_ci_and_large_diff() -> None:
    diff = (
        "diff --git a/.github/workflows/ci.yml b/.github/workflows/ci.yml\n"
        "--- a/.github/workflows/ci.yml\n"
        "+++ b/.github/workflows/ci.yml\n"
        "+name: hacked\n"
        "diff --git a/.env b/.env\n"
        "+++ b/.env\n"
        "+API_KEY=secret\n"
        "diff --git a/tests/test_a.py b/tests/test_a.py\n"
        "--- a/tests/test_a.py\n"
        "+++ b/tests/test_a.py\n"
        "-    assert add(1, 2) == 3\n"
        "+@pytest.mark.skip\n"
    )
    issues = run_mechanical_checks(diff, max_diff_lines=2)
    comments = " ".join(i["comment"] for i in issues)
    assert "CI workflow" in comments
    assert "secrets" in comments
    assert "Removes a test assertion" in comments
    assert "skip/xfail" in comments
    assert "exceeds limit" in comments


def test_run_review_blocks_approval_on_high_mechanical_issue(tmp_path: Path) -> None:
    diff = (
        "diff --git a/tests/test_x.py b/tests/test_x.py\n"
        "-assert x == 1\n"
    )
    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(
                create=lambda **_kw: SimpleNamespace(
                    choices=[
                        SimpleNamespace(
                            message=SimpleNamespace(
                                content='{"approved": true, "issues": []}',
                                tool_calls=None,
                            )
                        )
                    ]
                )
            )
        )
    )
    verdict = run_review(
        client=fake_client,
        model="fake",
        repo_root=tmp_path,
        task="fix",
        plan="plan",
        diff_text=diff,
    )
    assert verdict["approved"] is False
    assert any(i["severity"] == "high" for i in verdict["issues"])
    md = format_review_for_pr(verdict["approved"], verdict["issues"])
    assert "Changes Requested" in md


def test_phase4_reviewer_routes_back_to_coder_and_respects_max_rounds(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "ok.py").write_text("def f(): return 1\n", encoding="utf-8")
    (tmp_path / "test_ok.py").write_text(
        "import unittest\nfrom ok import f\n"
        "class T(unittest.TestCase):\n"
        "    def test_f(self): self.assertEqual(f(), 1)\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(
        "nova.agents.reviewer.get_git_diff",
        lambda _root: "diff --git a/ok.py b/ok.py\n+x = 1\n",
    )

    events: list[str] = []
    reviewer_replies = [
        '{"approved": false, "issues": [{"file": "ok.py", "severity": "medium", "comment": "Add docstring"}]}',
        '{"approved": true, "issues": []}',
    ]
    coder_calls = 0

    def fake_create(**kwargs):
        nonlocal coder_calls
        sys_prompt = kwargs["messages"][0]["content"]
        if "You are Nova's Code Reviewer" in sys_prompt:
            content = reviewer_replies.pop(0)
        elif "You are Nova's Planner" in sys_prompt:
            content = "1. Check ok.py"
        else:
            coder_calls += 1
            content = f"Coder done #{coder_calls}"
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=None))])

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    state = run_phase4(
        client=fake_client,  # type: ignore[arg-type]
        model="default",
        repo_root=tmp_path,
        task="check",
        test_command="python -B -m unittest discover -v",
        sandbox_mode="local",
        code_index=CodeIndex(embedder=_StubEmbedder(), qdrant_url=""),
        max_review_rounds=2,
        verbose=False,
        on_event=lambda step, _msg, _data: events.append(step),
    )

    assert state["tests_passed"] is True
    assert state["review_approved"] is True
    assert state["review_rounds"] == 2
    assert coder_calls == 2
    assert "review" in events
    assert "Approved" in state["review_markdown"]
