"""Phase 7: Unified LiteLLM router + Langfuse tracing (with local JSONL fallback).

Exposes `LiteLLMChatAdapter` with `.chat.completions.create(...)` so Phases 1-4
work seamlessly across 100+ free/local/cloud models with automatic fallbacks
and structured observability traces.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class NovaTracer:
    """Records structured LLM & tool traces to Langfuse (if configured) and local JSONL."""

    def __init__(self, trace_file: Path | None = None) -> None:
        self.trace_file = trace_file or Path(".nova_traces.jsonl")
        self._langfuse = None
        if os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import Langfuse

                self._langfuse = Langfuse()
            except Exception:
                self._langfuse = None

    def record_generation(
        self,
        name: str,
        model: str,
        latency_ms: float,
        status: str,
        message_count: int,
        error: str = "",
    ) -> None:
        event = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "name": name,
            "model": model,
            "latency_ms": round(latency_ms, 2),
            "status": status,
            "message_count": message_count,
            "error": error,
        }
        try:
            with self.trace_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
        except OSError:
            pass

        if self._langfuse is not None:
            try:
                self._langfuse.create_event(
                    name=name,
                    metadata=event,
                )
            except Exception:
                pass


class _LiteLLMCompletions:
    def __init__(
        self,
        completion_fn: Callable[..., Any],
        fallbacks: list[str] | None,
        tracer: NovaTracer,
    ) -> None:
        self._completion_fn = completion_fn
        self._fallbacks = fallbacks or []
        self._tracer = tracer

    def create(self, **kwargs: Any) -> Any:
        model = str(kwargs.get("model", ""))
        messages = kwargs.get("messages", [])
        started = time.perf_counter()

        call_kwargs = dict(kwargs)
        if self._fallbacks:
            call_kwargs["fallbacks"] = self._fallbacks

        try:
            response = self._completion_fn(**call_kwargs)
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._tracer.record_generation(
                name="litellm.completion",
                model=model,
                latency_ms=latency_ms,
                status="ok",
                message_count=len(messages),
            )
            return response
        except Exception as exc:
            latency_ms = (time.perf_counter() - started) * 1000.0
            self._tracer.record_generation(
                name="litellm.completion",
                model=model,
                latency_ms=latency_ms,
                status="error",
                message_count=len(messages),
                error=str(exc),
            )
            raise


class _LiteLLMChat:
    def __init__(self, completions: _LiteLLMCompletions) -> None:
        self.completions = completions


class LiteLLMChatAdapter:
    """Drop-in OpenAI-compatible client backed by LiteLLM + NovaTracer."""

    def __init__(
        self,
        fallbacks: list[str] | None = None,
        tracer: NovaTracer | None = None,
        completion_fn: Callable[..., Any] | None = None,
    ) -> None:
        if completion_fn is None:
            import litellm

            completion_fn = litellm.completion
        self.tracer = tracer or NovaTracer()
        self.chat = _LiteLLMChat(
            _LiteLLMCompletions(
                completion_fn=completion_fn,
                fallbacks=fallbacks,
                tracer=self.tracer,
            )
        )
