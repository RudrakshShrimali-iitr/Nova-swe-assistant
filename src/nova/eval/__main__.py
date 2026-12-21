"""Agent task benchmark runner (`python -m nova.eval`)."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from nova.config import get_settings
from nova.eval.retrieval import evaluate_retrieval, format_retrieval_table
from nova.integrations.llm import LiteLLMChatAdapter
from nova.observability.tracing import NovaTracer
from nova.phase4_agent import run_phase4

CASES_DIR = Path("tests/eval/cases")
RESULTS_DIR = Path("tests/eval/results")
RETRIEVAL_PAIRS = Path("tests/eval/retrieval_eval.json")


@dataclass
class CaseResult:
    case_id: str
    category: str
    language: str
    passed: bool
    test_retries: int
    wall_sec: float
    cost_usd: float
    error: str = ""


def load_cases(cases_dir: Path = CASES_DIR) -> list[tuple[Path, dict[str, Any]]]:
    loaded: list[tuple[Path, dict[str, Any]]] = []
    for meta_file in sorted(cases_dir.glob("*/case.json")):
        loaded.append((meta_file.parent, json.loads(meta_file.read_text(encoding="utf-8"))))
    return loaded


def run_hidden_checker(workspace: Path, checker_cmd: str, timeout: int = 20) -> bool:
    try:
        res = subprocess.run(
            checker_cmd,
            cwd=str(workspace),
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def check_baseline(current_rate: float, baseline_path: Path, max_drop: float = 0.10) -> tuple[bool, str]:
    if not baseline_path.exists():
        return True, f"No baseline found at {baseline_path}; skipping regression gate."
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    base_rate = float(baseline.get("pass_rate", 0.0))
    if current_rate < base_rate - max_drop:
        return (
            False,
            f"REGRESSION: pass_rate {current_rate:.2%} < baseline {base_rate:.2%} - {max_drop:.2%}",
        )
    return True, f"OK: pass_rate {current_rate:.2%} vs baseline {base_rate:.2%}"


def format_task_table(results: list[CaseResult]) -> str:
    passed = sum(1 for r in results if r.passed)
    lines = [
        f"**Pass rate:** {passed}/{len(results)} ({(passed / len(results) if results else 0):.0%})",
        "",
        "| Case | Category | Lang | Passed | Retries | Time (s) | Cost ($) |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        mark = "PASS" if r.passed else "FAIL"
        lines.append(
            f"| {r.case_id} | {r.category} | {r.language} | {mark} | {r.test_retries} | {r.wall_sec:.1f} | {r.cost_usd:.4f} |"
        )
    return "\n".join(lines)


def run_task_benchmark(
    cases_dir: Path = CASES_DIR,
    rag: bool = True,
    reviewer: bool = True,
    model_override: str | None = None,
    limit: int | None = None,
) -> list[CaseResult]:
    settings = get_settings()
    model = model_override or settings.nova_model
    cases = load_cases(cases_dir)
    if limit is not None:
        cases = cases[:limit]

    results: list[CaseResult] = []
    for case_dir, meta in cases:
        case_id = meta["id"]
        with tempfile.TemporaryDirectory(prefix=f"nova-eval-{case_id}-") as tmp:
            work = Path(tmp) / "repo"
            shutil.copytree(case_dir / "repo", work)
            started = time.perf_counter()
            tracer = NovaTracer(job_id=f"eval-{case_id}")
            client = LiteLLMChatAdapter(
                fallbacks=settings.fallback_models,
                tracer=tracer,
                api_key=settings.nova_api_key,
                base_url=settings.nova_base_url,
                max_cost_usd=settings.max_job_cost_usd,
            )
            retries = 0
            err = ""
            try:
                state = run_phase4(
                    client=client,  # type: ignore[arg-type]
                    model=model,
                    repo_root=work,
                    task=meta["task"],
                    test_command=meta.get("test_command", "echo ok"),
                    sandbox_mode="auto",
                    max_iterations=12 if rag else 12,
                    max_review_rounds=2 if reviewer else 0,
                    tracer=tracer,
                    verbose=False,
                )
                retries = int(state.get("test_retries", 0))
            except Exception as exc:
                err = str(exc)

            # Copy hidden checker in ONLY after Nova finishes (Nova never sees it)
            checker_file = case_dir / meta["hidden_checker"]
            shutil.copy(checker_file, work / checker_file.name)
            passed = run_hidden_checker(work, meta["checker_command"])
            results.append(
                CaseResult(
                    case_id=case_id,
                    category=meta["category"],
                    language=meta["language"],
                    passed=passed,
                    test_retries=retries,
                    wall_sec=round(time.perf_counter() - started, 2),
                    cost_usd=round(tracer.total_cost_usd, 6),
                    error=err,
                )
            )
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Step 7 Evaluation Benchmark")
    parser.add_argument("--retrieval", action="store_true", help="Run Qdrant recall@5 retrieval eval")
    parser.add_argument("--tasks", action="store_true", help="Run agent task benchmark")
    parser.add_argument("--no-rag", action="store_true", help="Ablation: disable RAG")
    parser.add_argument("--no-reviewer", action="store_true", help="Ablation: disable Reviewer")
    parser.add_argument("--model", default=None, help="Override model for LiteLLM ablation")
    parser.add_argument("--limit", type=int, default=None, help="Run only first N task cases")
    parser.add_argument("--baseline", default=None, help="Path to baseline JSON for regression gate")
    parser.add_argument("--max-drop", type=float, default=0.10, help="Max allowed pass-rate drop")
    args = parser.parse_args()

    if not args.retrieval and not args.tasks:
        args.retrieval = True

    if args.retrieval:
        scores = evaluate_retrieval(Path("src"), RETRIEVAL_PAIRS, k=5)
        print("## Retrieval Evaluation (recall@5)\n")
        print(format_retrieval_table(scores))
        print()

    if args.tasks:
        results = run_task_benchmark(
            rag=not args.no_rag,
            reviewer=not args.no_reviewer,
            model_override=args.model,
            limit=args.limit,
        )
        print("## Agent Task Benchmark\n")
        print(format_task_table(results))

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        pass_rate = (sum(1 for r in results if r.passed) / len(results)) if results else 0.0
        out_file = RESULTS_DIR / f"run_{stamp}.json"
        out_file.write_text(
            json.dumps(
                {
                    "timestamp": stamp,
                    "rag": not args.no_rag,
                    "reviewer": not args.no_reviewer,
                    "model": args.model,
                    "pass_rate": pass_rate,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nSaved results to {out_file}")

        if args.baseline:
            ok, msg = check_baseline(pass_rate, Path(args.baseline), max_drop=args.max_drop)
            print(msg)
            if not ok:
                raise SystemExit(1)


if __name__ == "__main__":
    main()
