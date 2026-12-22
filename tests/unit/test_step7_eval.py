"""Unit tests for Step 7 evaluation benchmark and retrieval recall@5 harness."""

import hashlib
import json
import re
import shutil
from pathlib import Path

from nova.eval.__main__ import check_baseline, load_cases, run_hidden_checker
from nova.eval.retrieval import evaluate_retrieval, format_retrieval_table
from nova.phase3_rag import CodeIndex


class _HashEmbedder:
    dense_dim = 16

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dense_dim
            for tok in re.findall(r"[a-zA-Z_]+", t.lower()):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % self.dense_dim] += 1.0
            n = sum(x * x for x in v) ** 0.5 or 1.0
            out.append([x / n for x in v])
        return out

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        out = []
        for t in texts:
            counts: dict[int, float] = {}
            for tok in re.findall(r"[a-zA-Z_]+", t.lower()):
                i = int(hashlib.md5(tok.encode()).hexdigest(), 16) % 10000
                counts[i] = counts.get(i, 0.0) + 1.0
            keys = sorted(counts)
            out.append((keys, [counts[k] for k in keys]))
        return out


def test_eval_cases_exist_multilang_and_fail_before_fix(tmp_path: Path) -> None:
    cases = load_cases(Path("tests/eval/cases"))
    assert len(cases) == 18
    langs = {meta["language"] for _, meta in cases}
    assert {"python", "javascript", "typescript", "dart"} <= langs

    for case_dir, meta in cases:
        work = tmp_path / meta["id"]
        shutil.copytree(case_dir / "repo", work)
        checker = case_dir / meta["hidden_checker"]
        shutil.copy(checker, work / checker.name)
        assert run_hidden_checker(work, meta["checker_command"]) is False, meta["id"]


def test_check_baseline_regression_gate(tmp_path: Path) -> None:
    bp = tmp_path / "baseline.json"
    bp.write_text(json.dumps({"pass_rate": 0.80}), encoding="utf-8")

    ok, _ = check_baseline(0.75, bp, max_drop=0.10)
    assert ok is True

    bad, msg = check_baseline(0.60, bp, max_drop=0.10)
    assert bad is False
    assert "REGRESSION" in msg


def test_evaluate_retrieval_dense_sparse_hybrid() -> None:
    idx = CodeIndex(embedder=_HashEmbedder(), collection_name="test_eval_ret", qdrant_url="")
    scores = evaluate_retrieval(Path("src"), Path("tests/eval/retrieval_eval.json"), k=5, code_index=idx)
    assert [s.mode for s in scores] == ["dense", "sparse", "hybrid"]
    assert all(s.total == 50 for s in scores)
    table = format_retrieval_table(scores)
    assert "| hybrid |" in table
    assert "Recall@5" in table
