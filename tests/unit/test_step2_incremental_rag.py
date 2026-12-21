"""Unit tests for Step 2: pydantic-settings, collection naming, & incremental Qdrant indexing."""

from pathlib import Path

from nova.config import Settings
from nova.phase3_rag import CodeIndex, collection_name_for_repo


class _StubEmbedder:
    dense_dim = 4

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([1], [1.0]) for _ in texts]


def test_collection_name_for_repo_sanitizes() -> None:
    assert (
        collection_name_for_repo("RudrakshShrimali-iitr/JEE_repo", "main")
        == "repo_rudrakshshrimali_iitr_jee_repo_main"
    )


def test_pydantic_settings_defaults() -> None:
    s = Settings(_env_file=None)
    assert s.nova_database_url
    assert isinstance(s.allowed_origins, list)
    assert "http://localhost:3000" in s.allowed_origins


def test_incremental_qdrant_indexing_skips_unchanged_and_deletes_removed(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")

    index = CodeIndex(embedder=_StubEmbedder(), collection_name="test_inc", qdrant_url="")

    # 1. First index: 2 new files
    stats1 = index.index_repository_incremental(tmp_path, commit_sha="sha1")
    assert stats1.indexed_files == 2
    assert stats1.skipped_files == 0
    assert stats1.deleted_files == 0

    # 2. Second index with NO changes: 0 changed files!
    stats2 = index.index_repository_incremental(tmp_path, commit_sha="sha1")
    assert stats2.indexed_files == 0
    assert stats2.skipped_files == 2
    assert stats2.deleted_files == 0
    assert "skipped 2 unchanged" in stats2.summary()

    # 3. Modify 1 file and delete 1 file
    (tmp_path / "a.py").write_text("def alpha():\n    return 99\n", encoding="utf-8")
    (tmp_path / "b.py").unlink()
    stats3 = index.index_repository_incremental(tmp_path, commit_sha="sha2")
    assert stats3.indexed_files == 1
    assert stats3.skipped_files == 0
    assert stats3.deleted_files == 1

    # Verify b.py points are gone and a.py has updated commit_sha
    hits = index.search("alpha", limit=5)
    assert all(h["file_path"] == "a.py" for h in hits)
    assert hits[0]["commit_sha"] == "sha2"
