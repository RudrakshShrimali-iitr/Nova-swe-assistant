"""Phase 7: Unified LiteLLM router + Langfuse tracing (with local JSONL fallback)."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class BudgetExceededError(RuntimeError):
    """Raised when a job's cumulative LLM cost exceeds MAX_JOB_COST_USD."""


def _compute_cost(response: Any) -> float:
    try:
        import litellm

        return float(litellm.completion_cost(completion_response=response) or 0.0)
    except Exception:
        return 0.0


def _extract_usage(response: Any) -> tuple[int, int]:
    usage = getattr(response, "usage", None)
    if usage is None:
        return 0, 0
    return int(getattr(usage, "prompt_tokens", 0) or 0), int(getattr(usage, "completion_tokens", 0) or 0)


class NovaTracer:
    """Records structured LLM & node spans to Langfuse (if configured) and local JSONL."""

    def __init__(
        self,
        trace_file: Path | None = None,
        job_id: str | int | None = None,
        langfuse_client: Any = None,
    ) -> None:
        self.trace_file = trace_file or Path(".nova_traces.jsonl")
        self.trace_id = str(job_id) if job_id is not None else ""
        self.total_cost_usd: float = 0.0
        self.total_prompt_tokens: int = 0
        self.total_completion_tokens: int = 0
        self.spans: list[dict[str, Any]] = []

        self._langfuse = langfuse_client
        if self._langfuse is None and os.getenv("LANGFUSE_PUBLIC_KEY") and os.getenv("LANGFUSE_SECRET_KEY"):
            try:
                from langfuse import Langfuse

                self._langfuse = Langfuse()
            except Exception:
                self._langfuse = None

    def _write_event(self, event: dict[str, Any]) -> None:
        self.spans.append(event)
        try:
            with self.trace_file.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event) + "\n")
        except OSError:
            pass
        if self._langfuse is not None:
            try:
                self._langfuse.create_event(name=event["name"], trace_id=self.trace_id or None, metadata=event)
            except Exception:
                pass

    def record_span(self, name: str, latency_ms: float, status: str = "ok", metadata: dict[str, Any] | None = None) -> None:
        self._write_event({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trace_id": self.trace_id,
            "kind": "span",
            "name": name,
            "latency_ms": round(latency_ms, 2),
            "status": status,
            **(metadata or {}),
        })

    def record_generation(
        self,
        name: str,
        model: str,
        latency_ms: float,
        status: str,
        message_count: int,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float = 0.0,
        error: str = "",
    ) -> None:
        self.total_prompt_tokens += prompt_tokens
        self.total_completion_tokens += completion_tokens
        self.total_cost_usd += cost_usd
        self._write_event({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "trace_id": self.trace_id,
            "kind": "generation",
            "name": name,
            "model": model,
            "latency_ms": round(latency_ms, 2),
            "status": status,
            "message_count": message_count,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_usd": round(cost_usd, 6),
            "error": error,
        })

    def check_budget(self, max_cost_usd: float | None) -> None:
        if max_cost_usd is not None and max_cost_usd > 0 and self.total_cost_usd > max_cost_usd:
            raise BudgetExceededError(
                f"Job budget exceeded: ${self.total_cost_usd:.4f} > max ${max_cost_usd:.4f}"
            )


class _LiteLLMCompletions:
    def __init__(
        self,
        completion_fn: Callable[..., Any],
        fallbacks: list[str] | None,
        tracer: NovaTracer,
        api_key: str | None = None,
        base_url: str | None = None,
        max_cost_usd: float | None = None,
    ) -> None:
        self._completion_fn = completion_fn
        self._fallbacks = fallbacks or []
        self._tracer = tracer
        self._api_key = api_key
        self._base_url = base_url
        self._max_cost_usd = max_cost_usd

    def create(self, **kwargs: Any) -> Any:
        self._tracer.check_budget(self._max_cost_usd)
        model = str(kwargs.get("model", ""))
        messages = kwargs.get("messages", [])
        started = time.perf_counter()

        call_kwargs = dict(kwargs)
        if self._base_url and "/" not in model:
            call_kwargs["model"] = f"openai/{model}"
        if self._api_key and "api_key" not in call_kwargs:
            call_kwargs["api_key"] = self._api_key
        if self._base_url and "base_url" not in call_kwargs:
            call_kwargs["base_url"] = self._base_url
        if self._fallbacks:
            call_kwargs["fallbacks"] = self._fallbacks

        try:
            response = self._completion_fn(**call_kwargs)
            latency_ms = (time.perf_counter() - started) * 1000.0
            prompt_toks, completion_toks = _extract_usage(response)
            cost_usd = _compute_cost(response)
            self._tracer.record_generation(
                name="litellm.completion",
                model=model,
                latency_ms=latency_ms,
                status="ok",
                message_count=len(messages),
                prompt_tokens=prompt_toks,
                completion_tokens=completion_toks,
                cost_usd=cost_usd,
            )
            self._tracer.check_budget(self._max_cost_usd)
            return response
        except BudgetExceededError:
            raise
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
        api_key: str | None = None,
        base_url: str | None = None,
        max_cost_usd: float | None = None,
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
                api_key=api_key,
                base_url=base_url,
                max_cost_usd=max_cost_usd,
            )
        )
