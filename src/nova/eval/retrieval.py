"""Retrieval evaluator: compare dense-only, sparse-only (BM25), and hybrid (RRF) recall@5."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import models

from nova.phase3_rag import CodeIndex


@dataclass(frozen=True)
class RetrievalScore:
    mode: str
    hits: int
    total: int
    k: int

    @property
    def recall_at_k(self) -> float:
        return (self.hits / self.total) if self.total else 0.0


def _search_mode(index: CodeIndex, query: str, mode: str, limit: int = 5) -> list[dict]:
    if mode == "hybrid":
        return index.search(query, limit=limit)
    if not index.client.collection_exists(index.collection_name):
        return []
    if mode == "dense":
        dense_q = index.embedder.embed_dense([query])[0]
        resp = index.client.query_points(
            collection_name=index.collection_name,
            query=dense_q,
            using="dense",
            limit=limit,
            with_payload=True,
        )
    elif mode == "sparse":
        indices, values = index.embedder.embed_sparse([query])[0]
        resp = index.client.query_points(
            collection_name=index.collection_name,
            query=models.SparseVector(indices=indices, values=values),
            using="sparse",
            limit=limit,
            with_payload=True,
        )
    else:
        raise ValueError(f"Unknown retrieval mode: {mode}")
    return [pt.payload or {} for pt in resp.points]


def evaluate_retrieval(
    repo_root: Path,
    pairs_path: Path,
    k: int = 5,
    code_index: CodeIndex | None = None,
) -> list[RetrievalScore]:
    pairs = json.loads(pairs_path.read_text(encoding="utf-8"))
    index = code_index or CodeIndex(collection_name="nova_eval_retrieval", qdrant_url="")
    index.index_repository(repo_root)

    scores: list[RetrievalScore] = []
    for mode in ("dense", "sparse", "hybrid"):
        hits = 0
        for item in pairs:
            results = _search_mode(index, item["query"], mode=mode, limit=k)
            found_files = {str(r.get("file_path", "")).replace("\\", "/") for r in results}
            expected = item["expected_file"].replace("\\", "/")
            if any(f.endswith(expected) for f in found_files):
                hits += 1
        scores.append(RetrievalScore(mode=mode, hits=hits, total=len(pairs), k=k))
    return scores


def format_retrieval_table(scores: list[RetrievalScore]) -> str:
    lines = [
        "| Mode | Hits | Total | Recall@5 |",
        "|---|---|---|---|",
    ]
    for s in scores:
        lines.append(f"| {s.mode} | {s.hits} | {s.total} | {s.recall_at_k:.2f} |")
    return "\n".join(lines)
