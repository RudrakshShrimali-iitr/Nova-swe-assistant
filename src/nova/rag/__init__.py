"""Code-aware RAG package."""

from nova.rag.chunker import CodeChunk, chunk_python_source, chunk_repository
from nova.rag.embedder import Embedder, FastEmbedProvider
from nova.rag.search import CodeIndex, format_search_results

__all__ = [
    "CodeChunk",
    "CodeIndex",
    "Embedder",
    "FastEmbedProvider",
    "chunk_python_source",
    "chunk_repository",
    "format_search_results",
]
