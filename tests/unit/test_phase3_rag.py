"""Unit tests for Phase 3 Tree-sitter chunking, Qdrant hybrid search, and search_code tool."""

import hashlib
import re
from pathlib import Path
from types import SimpleNamespace

from nova.phase3_agent import run_phase3
from nova.phase3_rag import CodeIndex, chunk_python_source, chunk_source, format_search_results


class DeterministicTestEmbedder:
    """Fast, offline embedder for tests (character trigram + token hash vectors)."""

    dense_dim = 16

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self.dense_dim
            for token in re.findall(r"[a-zA-Z_]+", text.lower()):
                bucket = int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dense_dim
                vec[bucket] += 1.0
            norm = sum(x * x for x in vec) ** 0.5 or 1.0
            vectors.append([x / norm for x in vec])
        return vectors

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        out: list[tuple[list[int], list[float]]] = []
        for text in texts:
            counts: dict[int, float] = {}
            for token in re.findall(r"[a-zA-Z_]+", text.lower()):
                idx = int(hashlib.md5(token.encode()).hexdigest(), 16) % 10000
                counts[idx] = counts.get(idx, 0.0) + 1.0
            indices = sorted(counts.keys())
            values = [counts[i] for i in indices]
            out.append((indices, values))
        return out


def test_tree_sitter_chunks_functions_and_classes() -> None:
    source = (
        "class Greeter:\n"
        "    def hello(self, name: str) -> str:\n"
        "        return f'hi {name}'\n\n"
        "def add(a: int, b: int) -> int:\n"
        "    return a + b\n"
    )
    chunks = chunk_python_source("app.py", source)
    symbols = [(c.kind, c.symbol_name, c.start_line, c.end_line) for c in chunks]

    assert ("class", "Greeter", 1, 3) in symbols
    assert ("function", "hello", 2, 3) in symbols
    assert ("function", "add", 5, 6) in symbols


def test_tree_sitter_chunks_tsx_and_js_and_dart_fallback(tmp_path: Path) -> None:
    tsx_src = (
        "export function LoginPage() {\n  return <form />;\n}\n\n"
        "const handleAuth = async (user: string) => {\n  return user;\n};\n"
    )
    tsx_chunks = chunk_source("project/src/LoginPage.tsx", tsx_src)
    tsx_names = {c.symbol_name for c in tsx_chunks}
    assert "LoginPage" in tsx_names
    assert "handleAuth" in tsx_names

    dart_src = "class BookingBloc {\n  void load() {}\n}\n"
    dart_chunks = chunk_source("lib/booking_bloc.dart", dart_src)
    assert len(dart_chunks) == 1
    assert dart_chunks[0].kind == "segment"

    (tmp_path / "LoginPage.tsx").write_text(tsx_src, encoding="utf-8")
    (tmp_path / "booking_bloc.dart").write_text(dart_src, encoding="utf-8")
    index = CodeIndex(embedder=DeterministicTestEmbedder())
    count = index.index_repository(tmp_path)
    assert count >= 3
    hits = index.search("LoginPage", limit=1)
    assert hits[0]["file_path"] == "LoginPage.tsx"


def test_chunk_repository_works_inside_nova_workspaces_parent(tmp_path: Path) -> None:
    nested_repo = tmp_path / ".nova_workspaces" / "job-1"
    nested_repo.mkdir(parents=True)
    (nested_repo / "app.js").write_text("function start() { return 1; }\n", encoding="utf-8")
    index = CodeIndex(embedder=DeterministicTestEmbedder())
    assert index.index_repository(nested_repo) >= 1


def test_qdrant_hybrid_search_returns_relevant_chunk(tmp_path: Path) -> None:
    (tmp_path / "billing.py").write_text(
        "def apply_discount(price: float, percent: float) -> float:\n"
        "    return price * (1 - percent / 100)\n",
        encoding="utf-8",
    )
    (tmp_path / "math_utils.py").write_text(
        "def average(nums: list[float]) -> float:\n"
        "    return sum(nums) / len(nums)\n",
        encoding="utf-8",
    )

    index = CodeIndex(embedder=DeterministicTestEmbedder())
    count = index.index_repository(tmp_path)
    assert count == 2

    results = index.search("apply_discount", limit=1)
    assert len(results) == 1
    assert results[0]["symbol_name"] == "apply_discount"
    assert results[0]["file_path"] == "billing.py"
    formatted = format_search_results(results)
    assert "apply_discount" in formatted


def _fake_response(content: str = "", tool_calls: list | None = None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_tool_call(call_id: str, name: str, arguments: str):
    return SimpleNamespace(
        id=call_id,
        function=SimpleNamespace(name=name, arguments=arguments),
    )


def test_phase3_agent_uses_search_code_tool(tmp_path: Path) -> None:
    (tmp_path / "auth.py").write_text(
        "def verify_token(token: str) -> bool:\n"
        "    return token.startswith('nova_')\n",
        encoding="utf-8",
    )

    responses = [
        _fake_response(content="1. Search for token verification."),
        _fake_response(
            tool_calls=[
                _fake_tool_call("s1", "search_code", '{"query": "verify_token", "limit": 1}')
            ]
        ),
        _fake_response(content="Found verify_token in auth.py."),
    ]
    seen_messages: list = []

    class FakeCompletions:
        def create(self, **kwargs):
            seen_messages.append(list(kwargs["messages"]))
            return responses.pop(0)

    fake_client = SimpleNamespace(chat=SimpleNamespace(completions=FakeCompletions()))
    index = CodeIndex(embedder=DeterministicTestEmbedder())
    state = run_phase3(
        client=fake_client,  # type: ignore[arg-type]
        model="fake-model",
        repo_root=tmp_path,
        task="Where is token verification?",
        code_index=index,
        max_iterations=5,
        verbose=False,
    )

    assert state["final_answer"] == "Found verify_token in auth.py."
    assert any(
        m.get("role") == "tool" and "verify_token" in m.get("content", "")
        for m in seen_messages[-1]
    )
