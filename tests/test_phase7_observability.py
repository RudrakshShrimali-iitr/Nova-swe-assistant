"""Unit tests for Phase 7 LiteLLM adapter and Langfuse/JSONL tracer."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from nova.phase7_observability import LiteLLMChatAdapter, NovaTracer


def test_litellm_adapter_records_ok_and_passes_fallbacks(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    tracer = NovaTracer(trace_file=trace_file)
    captured_kwargs: dict = {}

    def fake_completion(**kwargs):
        captured_kwargs.update(kwargs)
        msg = SimpleNamespace(content="ok", tool_calls=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    adapter = LiteLLMChatAdapter(
        fallbacks=["groq/llama-3.3-70b-versatile"],
        tracer=tracer,
        completion_fn=fake_completion,
    )
    resp = adapter.chat.completions.create(
        model="gemini/gemini-3.5-flash-lite",
        messages=[{"role": "user", "content": "hi"}],
    )

    assert resp.choices[0].message.content == "ok"
    assert captured_kwargs["fallbacks"] == ["groq/llama-3.3-70b-versatile"]

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["status"] == "ok"
    assert events[0]["model"] == "gemini/gemini-3.5-flash-lite"


def test_litellm_adapter_records_errors(tmp_path: Path) -> None:
    trace_file = tmp_path / "traces.jsonl"
    tracer = NovaTracer(trace_file=trace_file)

    def failing_completion(**kwargs):
        raise RuntimeError("rate limit")

    adapter = LiteLLMChatAdapter(tracer=tracer, completion_fn=failing_completion)
    with pytest.raises(RuntimeError, match="rate limit"):
        adapter.chat.completions.create(model="test-model", messages=[])

    events = [json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()]
    assert len(events) == 1
    assert events[0]["status"] == "error"
    assert "rate limit" in events[0]["error"]
