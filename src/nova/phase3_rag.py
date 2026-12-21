"""Phase 3: Multi-language code-aware RAG with Tree-sitter AST + persistent incremental Qdrant."""

from __future__ import annotations

import argparse
import hashlib
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import tree_sitter_javascript as tsjs
import tree_sitter_python as tspython
import tree_sitter_typescript as tsts
from qdrant_client import QdrantClient, models
from tree_sitter import Language, Node, Parser

from nova.config import get_settings

PY_LANGUAGE = Language(tspython.language())
TS_LANGUAGE = Language(tsts.language_typescript())
TSX_LANGUAGE = Language(tsts.language_tsx())
JS_LANGUAGE = Language(tsjs.language())

LANGUAGE_BY_EXT: dict[str, Language] = {
    ".py": PY_LANGUAGE,
    ".ts": TS_LANGUAGE,
    ".tsx": TSX_LANGUAGE,
    ".js": JS_LANGUAGE,
    ".jsx": JS_LANGUAGE,
    ".mjs": JS_LANGUAGE,
    ".cjs": JS_LANGUAGE,
}

TEXT_CODE_EXTS = {
    *LANGUAGE_BY_EXT.keys(),
    ".dart", ".go", ".rs", ".java", ".kt", ".c", ".cpp", ".h", ".hpp",
    ".cs", ".rb", ".php", ".swift", ".sql", ".css", ".scss", ".html",
    ".yaml", ".yml", ".toml", ".md",
}

DEFAULT_COLLECTION = "nova_code"
SKIP_DIRS = {
    ".venv", ".git", "__pycache__", ".pytest_cache", ".nova_qdrant",
    ".nova_workspaces", "node_modules", ".next", "dist", "build", ".dart_tool",
}
SKIP_FILES = {"package-lock.json", "yarn.lock", "pnpm-lock.yaml"}
MAX_FILE_BYTES = 200_000


@dataclass(frozen=True)
class CodeChunk:
    file_path: str
    symbol_name: str
    kind: str
    start_line: int
    end_line: int
    text: str


@dataclass(frozen=True)
class IndexStats:
    indexed_files: int
    skipped_files: int
    deleted_files: int
    indexed_chunks: int

    def summary(self) -> str:
        return (
            f"indexed {self.indexed_files} new/changed, "
            f"skipped {self.skipped_files} unchanged, "
            f"deleted {self.deleted_files} removed "
            f"({self.indexed_chunks} chunks upserted)"
        )


class Embedder(Protocol):
    dense_dim: int
    def embed_dense(self, texts: list[str]) -> list[list[float]]: ...
    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]: ...


class FastEmbedProvider:
    def __init__(self, dense_model: str = "BAAI/bge-small-en-v1.5", sparse_model: str = "Qdrant/bm25") -> None:
        from fastembed import SparseTextEmbedding, TextEmbedding
        self._dense = TextEmbedding(model_name=dense_model)
        self._sparse = SparseTextEmbedding(model_name=sparse_model)
        self.dense_dim = 384

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._dense.embed(texts)]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [(vec.indices.tolist(), vec.values.tolist()) for vec in self._sparse.embed(texts)]


def collection_name_for_repo(owner_repo: str, branch: str = "main") -> str:
    raw = f"repo_{owner_repo}_{branch}".lower()
    return re.sub(r"[^a-z0-9_]+", "_", raw).strip("_")


def compute_file_hash(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8", errors="replace")).hexdigest()


def _extract_symbol_name(node: Node) -> str:
    name_node = node.child_by_field_name("name")
    if name_node and name_node.text:
        return name_node.text.decode("utf-8", errors="replace")
    return "<anonymous>"


def _extract_js_lexical_name(node: Node) -> str | None:
    for child in node.children:
        if child.type == "variable_declarator":
            val = child.child_by_field_name("value")
            if val and val.type in ("arrow_function", "function_expression"):
                name_node = child.child_by_field_name("name")
                if name_node and name_node.text:
                    return name_node.text.decode("utf-8", errors="replace")
    return None


def chunk_text_lines(file_path: str, source: str, window: int = 60, overlap: int = 10) -> list[CodeChunk]:
    lines = source.splitlines()
    if not lines:
        return []
    chunks: list[CodeChunk] = []
    step = max(1, window - overlap)
    for start in range(0, len(lines), step):
        end = min(len(lines), start + window)
        text = "\n".join(lines[start:end]).strip()
        if text:
            chunks.append(CodeChunk(file_path=file_path, symbol_name=f"{Path(file_path).stem}:{start + 1}-{end}", kind="segment", start_line=start + 1, end_line=end, text=text))
        if end >= len(lines):
            break
    return chunks


def chunk_source(file_path: str, source: str) -> list[CodeChunk]:
    ext = Path(file_path).suffix.lower()
    language = LANGUAGE_BY_EXT.get(ext)
    if language is None:
        return chunk_text_lines(file_path, source)
    source_bytes = source.encode("utf-8")
    tree = Parser(language).parse(source_bytes)
    chunks: list[CodeChunk] = []

    def visit(node: Node) -> None:
        if node.type in ("function_definition", "class_definition", "function_declaration", "class_declaration", "method_definition"):
            kind = "class" if "class" in node.type else "function"
            chunks.append(CodeChunk(file_path=file_path, symbol_name=_extract_symbol_name(node), kind=kind, start_line=node.start_point[0] + 1, end_line=node.end_point[0] + 1, text=source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")))
            if "class" in node.type:
                for child in node.children:
                    visit(child)
            return
        if node.type == "lexical_declaration":
            sym = _extract_js_lexical_name(node)
            if sym:
                chunks.append(CodeChunk(file_path=file_path, symbol_name=sym, kind="function", start_line=node.start_point[0] + 1, end_line=node.end_point[0] + 1, text=source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")))
                return
        for child in node.children:
            visit(child)

    visit(tree.root_node)
    if not chunks and source.strip():
        chunks.append(CodeChunk(file_path=file_path, symbol_name=Path(file_path).stem, kind="module", start_line=1, end_line=len(source.splitlines()), text=source.strip()))
    return chunks


def chunk_python_source(file_path: str, source: str) -> list[CodeChunk]:
    return chunk_source(file_path, source)


def _iter_repo_files(repo_root: Path) -> dict[str, str]:
    root = repo_root.resolve()
    files: dict[str, str] = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts) or path.name in SKIP_FILES or path.suffix.lower() not in TEXT_CODE_EXTS:
            continue
        try:
            if path.stat().st_size > MAX_FILE_BYTES:
                continue
            files[rel.as_posix()] = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return files


def chunk_repository(repo_root: Path) -> list[CodeChunk]:
    all_chunks: list[CodeChunk] = []
    for rel_path, source in _iter_repo_files(repo_root).items():
        all_chunks.extend(chunk_source(rel_path, source))
    return all_chunks


class CodeIndex:
    def __init__(self, client: QdrantClient | None = None, embedder: Embedder | None = None, collection_name: str = DEFAULT_COLLECTION, qdrant_url: str | None = None) -> None:
        if client is not None:
            self.client = client
        else:
            url = (qdrant_url if qdrant_url is not None else get_settings().nova_qdrant_url).strip()
            self.client = QdrantClient(url=url) if url else QdrantClient(":memory:")
        self.embedder: Embedder = embedder or FastEmbedProvider()
        self.collection_name = collection_name
        self.last_stats = IndexStats(0, 0, 0, 0)

    def _ensure_collection(self) -> None:
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={"dense": models.VectorParams(size=self.embedder.dense_dim, distance=models.Distance.COSINE)},
                sparse_vectors_config={"sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)},
            )

    def _existing_hashes(self) -> dict[str, tuple[str, list[str | int]]]:
        result: dict[str, tuple[str, list[str | int]]] = {}
        if not self.client.collection_exists(self.collection_name):
            return result
        offset = None
        while True:
            points, next_offset = self.client.scroll(collection_name=self.collection_name, limit=256, offset=offset, with_payload=True, with_vectors=False)
            for pt in points:
                payload = pt.payload or {}
                fp, fh = str(payload.get("file_path", "")), str(payload.get("file_hash", ""))
                if not fp:
                    continue
                if fp in result:
                    result[fp][1].append(pt.id)
                else:
                    result[fp] = (fh, [pt.id])
            if next_offset is None:
                break
            offset = next_offset
        return result

    def index_repository_incremental(self, repo_root: Path, commit_sha: str = "") -> IndexStats:
        files = _iter_repo_files(repo_root)
        self._ensure_collection()
        existing = self._existing_hashes()
        current_hashes = {fp: compute_file_hash(src) for fp, src in files.items()}
        removed_files = [fp for fp in existing if fp not in current_hashes]
        changed_files = [fp for fp, fh in current_hashes.items() if fp not in existing or existing[fp][0] != fh]
        skipped_files = len(current_hashes) - len(changed_files)
        ids_to_delete: list[str | int] = []
        for fp in [*removed_files, *changed_files]:
            if fp in existing:
                ids_to_delete.extend(existing[fp][1])
        if ids_to_delete:
            self.client.delete(collection_name=self.collection_name, points_selector=models.PointIdsList(points=ids_to_delete))
        new_chunks = [(chunk, current_hashes[fp]) for fp in changed_files for chunk in chunk_source(fp, files[fp])]
        if new_chunks:
            texts = [f"{c.file_path} {c.kind} {c.symbol_name}\n{c.text}" for c, _ in new_chunks]
            dense_vecs = self.embedder.embed_dense(texts)
            sparse_vecs = self.embedder.embed_sparse(texts)
            points = [
                models.PointStruct(
                    id=str(uuid.uuid4()),
                    vector={"dense": dense_vecs[idx], "sparse": models.SparseVector(indices=sparse_vecs[idx][0], values=sparse_vecs[idx][1])},
                    payload={"file_path": chunk.file_path, "file_hash": fh, "commit_sha": commit_sha, "symbol_name": chunk.symbol_name, "kind": chunk.kind, "start_line": chunk.start_line, "end_line": chunk.end_line, "text": chunk.text},
                )
                for idx, (chunk, fh) in enumerate(new_chunks)
            ]
            self.client.upsert(collection_name=self.collection_name, points=points)
        stats = IndexStats(indexed_files=len(changed_files), skipped_files=skipped_files, deleted_files=len(removed_files), indexed_chunks=len(new_chunks))
        self.last_stats = stats
        return stats

    def index_repository(self, repo_root: Path, commit_sha: str = "") -> int:
        self.index_repository_incremental(repo_root, commit_sha=commit_sha)
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(self.client.count(collection_name=self.collection_name, exact=True).count)

    def search(self, query: str, limit: int = 5) -> list[dict]:
        if not self.client.collection_exists(self.collection_name):
            return []
        dense_q = self.embedder.embed_dense([query])[0]
        sparse_indices, sparse_values = self.embedder.embed_sparse([query])[0]
        response = self.client.query_points(
            collection_name=self.collection_name,
            prefetch=[
                models.Prefetch(query=dense_q, using="dense", limit=limit * 2),
                models.Prefetch(query=models.SparseVector(indices=sparse_indices, values=sparse_values), using="sparse", limit=limit * 2),
            ],
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            limit=limit,
            with_payload=True,
        )
        return [{"score": pt.score, **(pt.payload or {})} for pt in response.points]


def format_search_results(results: list[dict]) -> str:
    if not results:
        return "No matching code chunks found."
    return "\n\n".join(f"[{i}] {r['file_path']}:{r['start_line']}-{r['end_line']} ({r['kind']} {r['symbol_name']}, score={r['score']:.4f})\n{r['text']}" for i, r in enumerate(results, start=1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 3: Multi-Language Incremental Hybrid RAG")
    parser.add_argument("--repo", default="sample_repo")
    parser.add_argument("--query", required=True)
    parser.add_argument("--limit", type=int, default=3)
    args = parser.parse_args()
    index = CodeIndex()
    stats = index.index_repository_incremental(Path(args.repo))
    print(f"[RAG] {stats.summary()}\n")
    print(format_search_results(index.search(args.query, limit=args.limit)))


if __name__ == "__main__":
    main()
