"""Unit tests for Step 3: LiteLLM cost/budget guard, per-role models, and Langfuse child spans."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from nova.config import Settings
from nova.phase3_rag import CodeIndex
from nova.phase4_agent import run_phase4
from nova.phase7_observability import BudgetExceededError, LiteLLMChatAdapter, NovaTracer


class _StubEmbedder:
    dense_dim = 4

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([0], [1.0]) for _ in texts]


def test_per_role_model_settings_and_fallbacks() -> None:
    s = Settings(
        _env_file=None,
        nova_model="gemini-3.5-flash-lite",
        planner_model="groq/llama-3.3-70b-versatile",
        llm_fallbacks="groq/llama-3.3-70b-versatile, ollama/qwen2.5-coder:7b",
    )
    assert s.resolved_planner_model == "groq/llama-3.3-70b-versatile"
    assert s.resolved_coder_model == "gemini-3.5-flash-lite"
    assert s.fallback_models == ["groq/llama-3.3-70b-versatile", "ollama/qwen2.5-coder:7b"]


def test_litellm_tracks_usage_cost_and_enforces_budget(tmp_path: Path, monkeypatch) -> None:
    tracer = NovaTracer(trace_file=tmp_path / "t.jsonl", job_id="job-42")
    monkeypatch.setattr("nova.phase7_observability._compute_cost", lambda _r: 0.30)

    def fake_completion(**kwargs):
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="hi", tool_calls=None))],
            usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
        )

    adapter = LiteLLMChatAdapter(
        fallbacks=["backup-model"],
        tracer=tracer,
        completion_fn=fake_completion,
        max_cost_usd=0.25,
    )

    with pytest.raises(BudgetExceededError, match="Job budget exceeded"):
        adapter.chat.completions.create(model="primary", messages=[{"role": "user", "content": "hi"}])

    assert tracer.trace_id == "job-42"
    assert tracer.total_prompt_tokens == 100
    assert tracer.total_completion_tokens == 50
    assert tracer.total_cost_usd == pytest.approx(0.30)


def test_phase4_uses_per_role_models_and_records_child_spans(tmp_path: Path) -> None:
    (tmp_path / "ok.py").write_text("def f(): return 1\n", encoding="utf-8")
    (tmp_path / "test_ok.py").write_text(
        "import unittest\nfrom ok import f\n"
        "class T(unittest.TestCase):\n"
        "    def test_f(self): self.assertEqual(f(), 1)\n",
        encoding="utf-8",
    )

    called_models: list[str] = []
    responses = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="1. Check", tool_calls=None))]),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="c1",
                                function=SimpleNamespace(name="read_file", arguments='{"path": "ok.py"}'),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Done", tool_calls=None))]),
    ]

    def fake_create(**kwargs):
        called_models.append(kwargs["model"])
        return responses.pop(0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    tracer = NovaTracer(trace_file=tmp_path / "spans.jsonl", job_id="77")

    state = run_phase4(
        client=fake_client,  # type: ignore[arg-type]
        model="default-model",
        planner_model="planner-model-x",
        coder_model="coder-model-y",
        tracer=tracer,
        repo_root=tmp_path,
        task="check",
        test_command="python -B -m unittest discover -v",
        sandbox_mode="local",
        code_index=CodeIndex(embedder=_StubEmbedder(), qdrant_url=""),
        verbose=False,
    )

    assert state["tests_passed"] is True
    assert called_models[0] == "planner-model-x"
    assert called_models[1:] == ["coder-model-y", "coder-model-y"]

    span_names = [s["name"] for s in tracer.spans]
    assert "node.planner" in span_names
    assert "node.coder" in span_names
    assert "tool.read_file" in span_names
    assert "node.tester" in span_names
