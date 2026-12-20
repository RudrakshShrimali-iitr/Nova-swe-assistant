"""Phase 3: Code-aware RAG with Tree-sitter AST chunking, FastEmbed, and Qdrant hybrid search.

Demonstrates:
- Parsing Python files with Tree-sitter into function/class AST chunks (never mid-function splits)
- Computing free local dense embeddings (BAAI/bge-small-en-v1.5) + sparse BM25 vectors (Qdrant/bm25)
- Storing & querying both in Qdrant (local mode, no Docker required) with Reciprocal Rank Fusion (RRF)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import tree_sitter_python as tspython
from qdrant_client import QdrantClient, models
from tree_sitter import Language, Node, Parser

PY_LANGUAGE = Language(tspython.language())
DEFAULT_COLLECTION = "nova_code"
SKIP_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", ".nova_qdrant", "node_modules"}


@dataclass(frozen=True)
class CodeChunk:
    """A single AST-aligned code chunk extracted from a repository file."""

    file_path: str
    symbol_name: str
    kind: str  # "function", "class", or "module"
    start_line: int
    end_line: int
    text: str


class Embedder(Protocol):
    """Protocol for dense + sparse embedding providers (real FastEmbed or test stub)."""

    dense_dim: int

    def embed_dense(self, texts: list[str]) -> list[list[float]]: ...

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]: ...


class FastEmbedProvider:
    """Free, local CPU embeddings using FastEmbed (dense BGE + sparse BM25)."""

    def __init__(
        self,
        dense_model: str = "BAAI/bge-small-en-v1.5",
        sparse_model: str = "Qdrant/bm25",
    ) -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding

        self._dense = TextEmbedding(model_name=dense_model)
        self._sparse = SparseTextEmbedding(model_name=sparse_model)
        self.dense_dim = 384

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._dense.embed(texts)]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [
            (vec.indices.tolist(), vec.values.tolist())
            for vec in self._sparse.embed(texts)
        ]


def _extract_symbol_name(node: Node) -> str:
    name_node = node.child_by_field_name("name")
    if name_node and name_node.text:
        return name_node.text.decode("utf-8", errors="replace")
    return "<anonymous>"


def chunk_python_source(file_path: str, source: str) -> list[CodeChunk]:
    """Parse Python source with Tree-sitter and return function/class AST chunks."""
    source_bytes = source.encode("utf-8")
    parser = Parser(PY_LANGUAGE)
    tree = parser.parse(source_bytes)

    chunks: list[CodeChunk] = []

    def visit(node: Node) -> None:
        if node.type in ("function_definition", "class_definition"):
            kind = "function" if node.type == "function_definition" else "class"
            chunks.append(
                CodeChunk(
                    file_path=file_path,
                    symbol_name=_extract_symbol_name(node),
                    kind=kind,
                    start_line=node.start_point[0] + 1,
                    end_line=node.end_point[0] + 1,
                    text=source_bytes[node.start_byte : node.end_byte].decode(
                        "utf-8", errors="replace"
                    ),
                )
            )
            # Recurse into classes so individual methods are also indexed
            if node.type == "class_definition":
                for child in node.children:
                    visit(child)
            return

        for child in node.children:
            visit(child)

    visit(tree.root_node)

    if not chunks and source.strip():
        lines = source.splitlines()
        chunks.append(
            CodeChunk(
                file_path=file_path,
                symbol_name=Path(file_path).stem,
                kind="module",
                start_line=1,
                end_line=len(lines),
                text=source.strip(),
            )
        )
    return chunks


def chunk_repository(repo_root: Path) -> list[CodeChunk]:
    """Walk repo_root and chunk all Python files using Tree-sitter."""
    root = repo_root.resolve()
    all_chunks: list[CodeChunk] = []

    for path in sorted(root.rglob("*.py")):
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        rel = path.relative_to(root).as_posix()
        source = path.read_text(encoding="utf-8", errors="replace")
        all_chunks.extend(chunk_python_source(rel, source))
    return all_chunks


class CodeIndex:
    """Qdrant hybrid search index (dense + sparse BM25 with RRF fusion)."""

    def __init__(
        self,
        client: QdrantClient | None = None,
        embedder: Embedder | None = None,
        collection_name: str = DEFAULT_COLLECTION,
    ) -> None:
        self.client = client or QdrantClient(":memory:")
        self.embedder: Embedder = embedder or FastEmbedProvider()
        self.collection_name = collection_name

    def index_repository(self, repo_root: Path) -> int:
        """Chunk repo_root with Tree-sitter and upsert dense+sparse vectors into Qdrant."""
        chunks = chunk_repository(repo_root)
        if not chunks:
            return 0

        if self.client.collection_exists(self.collection_name):
            self.client.delete_collection(self.collection_name)

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=self.embedder.dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)
            },
        )

        texts = [
            f"{c.file_path} {c.kind} {c.symbol_name}\n{c.text}" for c in chunks
        ]
        dense_vecs = self.embedder.embed_dense(texts)
        sparse_vecs = self.embedder.embed_sparse(texts)

        points = [
            models.PointStruct(
                id=idx,
                vector={
                    "dense": dense_vecs[idx],
                    "sparse": models.SparseVector(
                        indices=sparse_vecs[idx][0],
                        values=sparse_vecs[idx][1],
                    ),
                },
                payload={
                    "file_path": chunk.file_path,
                    "symbol_name": chunk.symbol_name,
                    "kind": chunk.kind,
                    "start_line": chunk.start_line,
                    "end_line": chunk.end_line,
                    "text": chunk.text,
                },
            )
            for idx, chunk in enumerate(chunks)
        ]
        self.client.upsert(collection_name=self.collection_name, points=points)
        return len(chunks)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Run hybrid search (dense + sparse BM25 fused via RRF) and return top chunks."""
        if not self.client.collection_exists(self.collection_name):
            return []

        dense_q = self.embedder.embed_dense([query])[0]
        sparse_indices, sparse_values = self.embedder.embed_sparse([query])[0]

        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense_q, using="dense", limit=limit * 2),
                models.Prefetch(
                    query=models.SparseVector(
                        indices=sparse_indices, values=sparse_values
                    ),
                    using="sparse",
                    limit=limit * 2,
                ),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [
            {
                "score": pt.score,
                **(pt.payload or {}),
            }
            for pt in response.points
        ]


def format_search_results(results: list[dict]) -> str:
    """Format Qdrant search results into a compact, context-friendly string."""
    if not results:
        return "No matching code chunks found."
    blocks: list[str] = []
    for i, r in enumerate(results, start=1):
        blocks.append(
            f"[{i}] {r['file_path']}:{r['start_line']}-{r['end_line']} "
            f"({r['kind']} {r['symbol_name']}, score={r['score']:.4f})\n"
            f"{r['text']}"
        )
    return "\n\n".join(blocks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 3: Tree-sitter + Qdrant Hybrid RAG")
    parser.add_argument("--repo", default="sample_repo", help="Repository to index")
    parser.add_argument("--query", required=True, help="Search query")
    parser.add_argument("--limit", type=int, default=3, help="Number of chunks to return")
    args = parser.parse_args()

    index = CodeIndex()
    count = index.index_repository(Path(args.repo))
    print(f"Indexed {count} Tree-sitter AST chunks from '{args.repo}'.\n")
    results = index.search(args.query, limit=args.limit)
    print(format_search_results(results))


if __name__ == "__main__":
    main()
