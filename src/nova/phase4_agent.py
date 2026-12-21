"""Phase 4: Sandboxed execution + autonomous test-debug & review loop."""

from __future__ import annotations

import argparse
import json
import operator
import re
import time
from pathlib import Path
from typing import Annotated, Any, Callable, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import APIStatusError, OpenAI

from nova.agents.reviewer import format_review_for_pr, get_git_diff, run_review
from nova.phase1_agent import build_client_from_env, read_file
from nova.phase2_langgraph import PLANNER_SYSTEM_PROMPT, _msg_to_dict, write_file
from nova.phase3_agent import PHASE3_CODER_PROMPT, PHASE3_TOOLS
from nova.phase3_rag import SKIP_DIRS, CodeIndex, format_search_results
from nova.phase4_sandbox import Sandbox, create_sandbox

EventCallback = Callable[[str, str, dict[str, Any] | None], None]


def _list_repo_tree(repo_root: Path, max_files: int = 80) -> str:
    root = repo_root.resolve()
    files: list[str] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        files.append(rel.as_posix())
        if len(files) >= max_files:
            files.append(f"... (truncated at {max_files} files)")
            break
    return "\n".join(files) if files else "(empty repository)"


def _parse_retry_delay(err_text: str, default: float = 5.0) -> float:
    match = re.search(r"retry in\s+([0-9]+(?:\.[0-9]+)?)s", err_text, re.IGNORECASE)
    return min(30.0, float(match.group(1)) + 1.0) if match else default


def _call_llm_with_retry(client: OpenAI, emit: EventCallback, step: str, label: str, **kwargs: Any) -> Any:
    for attempt in range(4):
        try:
            return client.chat.completions.create(**kwargs)
        except APIStatusError as exc:
            detail = exc.response.text or str(exc)
            if exc.status_code in (429, 500, 502, 503) and attempt < 3:
                delay = _parse_retry_delay(detail, default=5.0 * (attempt + 1))
                emit(step, f"{label} error ({exc.status_code}), retrying in {delay:.0f}s...", {"retry": attempt + 1})
                time.sleep(delay)
                continue
            raise RuntimeError(f"{label} API error {exc.status_code}: {detail}") from exc
    raise RuntimeError(f"{label} failed after retries.")


class Phase4State(TypedDict):
    task: str
    repo_root: str
    test_command: str
    plan: str
    messages: Annotated[list[dict[str, Any]], operator.add]
    iteration: int
    max_iterations: int
    test_retries: int
    max_test_retries: int
    tests_passed: bool
    review_rounds: int
    max_review_rounds: int
    review_approved: bool
    review_issues: list[dict[str, str]]
    review_markdown: str
    final_answer: str


def build_phase4_graph(
    client: OpenAI,
    model: str,
    code_index: CodeIndex,
    sandbox: Sandbox,
    verbose: bool = True,
    on_event: EventCallback | None = None,
    planner_model: str | None = None,
    coder_model: str | None = None,
    reviewer_model: str | None = None,
    tracer: Any = None,
    mcp_client: Any = None,
):
    active_planner_model = planner_model or model
    active_coder_model = coder_model or model
    active_reviewer_model = reviewer_model or model

    def _emit(step: str, message: str, data: dict[str, Any] | None = None) -> None:
        if on_event is not None:
            on_event(step, message, data)

    def _span(name: str, started: float, status: str = "ok", metadata: dict[str, Any] | None = None) -> None:
        if tracer is not None:
            tracer.record_span(name=name, latency_ms=(time.perf_counter() - started) * 1000.0, status=status, metadata=metadata)

    def planner_node(state: Phase4State) -> dict[str, Any]:
        started = time.perf_counter()
        _emit("planning", "Planner inspecting repository files.", None)
        repo_tree = _list_repo_tree(Path(state["repo_root"]))
        resp = _call_llm_with_retry(client, _emit, "planning", "Planner", model=active_planner_model, messages=[{"role": "system", "content": PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": f"Task: {state['task']}\n\nFiles in repo:\n{repo_tree}"}])
        plan_text = resp.choices[0].message.content or "1. Search code, fix bug, verify tests."
        if verbose:
            print(f"\n[Planner] Plan:\n{plan_text}\n")
        _emit("planning", "Plan created.", {"plan": plan_text})
        _span("node.planner", started, metadata={"model": active_planner_model})
        return {"plan": plan_text, "messages": [{"role": "system", "content": PHASE3_CODER_PROMPT + "\nBe efficient: do NOT run ls/dir to rediscover files already listed below. Use search_code or read_file directly."}, {"role": "user", "content": f"Task: {state['task']}\n\nRepository files:\n{repo_tree}\n\nPlan to follow:\n{plan_text}"}]}

    def coder_node(state: Phase4State) -> dict[str, Any]:
        started = time.perf_counter()
        next_iter = state["iteration"] + 1
        _emit("coding", f"Coder step {next_iter}/{state['max_iterations']}.", {"iteration": next_iter})
        resp = _call_llm_with_retry(client, _emit, "coding", "Coder", model=active_coder_model, messages=state["messages"], tools=PHASE3_TOOLS, tool_choice="auto")
        _span("node.coder", started, metadata={"model": active_coder_model, "iteration": next_iter})
        entry = _msg_to_dict(resp.choices[0].message)
        update: dict[str, Any] = {"messages": [entry], "iteration": next_iter}
        if not entry.get("tool_calls"):
            update["final_answer"] = entry.get("content", "")
        elif next_iter >= state["max_iterations"]:
            # Force one final no-tools summary so the user always sees what was found & fixed
            try:
                summary_resp = _call_llm_with_retry(
                    client,
                    _emit,
                    "coding",
                    "CoderSummary",
                    model=active_coder_model,
                    messages=[
                        *state["messages"],
                        {
                            "role": "user",
                            "content": (
                                "You reached the maximum step limit. Stop calling tools now. "
                                "Clearly list: (1) every error/issue you found with exact file path, "
                                "(2) what you changed or corrected code, and (3) anything remaining."
                            ),
                        },
                    ],
                )
                update["final_answer"] = (
                    summary_resp.choices[0].message.content
                    or f"Stopped: reached max_iterations ({state['max_iterations']})."
                )
            except Exception:
                update["final_answer"] = f"Stopped: reached max_iterations ({state['max_iterations']})."
        return update

    def tools_node(state: Phase4State) -> dict[str, Any]:
        repo_root = Path(state["repo_root"])
        tool_messages = []
        for tc in state["messages"][-1].get("tool_calls", []):
            tool_started = time.perf_counter()
            fn = tc["function"]
            name, raw_args = fn["name"], fn["arguments"]
            if verbose:
                print(f"[Tools Iter {state['iteration']}/{state['max_iterations']} | {sandbox.name}] -> {name}({raw_args[:120]})")
            _emit("tools", f"{name}({raw_args[:100]})", {"iteration": state["iteration"], "tool": name})
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError as exc:
                result = f"Error: Invalid JSON arguments for {name}: {exc}"
            else:
                if mcp_client is not None:
                    result = mcp_client.call_tool(name, args)
                elif name == "read_file":
                    result = read_file(repo_root=repo_root, path=str(args.get("path", "")), start_line=args.get("start_line"), end_line=args.get("end_line"))
                elif name == "write_file":
                    result = write_file(repo_root=repo_root, path=str(args.get("path", "")), content=str(args.get("content", "")))
                elif name == "run_command":
                    result = sandbox.run(str(args.get("command", ""))).format()
                elif name == "search_code":
                    result = format_search_results(code_index.search(query=str(args.get("query", "")), limit=int(args.get("limit", 3))))
                else:
                    result = f"Error: Unknown tool '{name}'"
            span_name = f"mcp.tool.{name}" if mcp_client is not None else f"tool.{name}"
            _span(span_name, tool_started, metadata={"iteration": state["iteration"], "transport": "mcp" if mcp_client is not None else "direct"})
            tool_messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        return {"messages": tool_messages}

    def tester_node(state: Phase4State) -> dict[str, Any]:
        started = time.perf_counter()
        res = sandbox.run(state["test_command"])
        passed = res.exit_code == 0
        _span("node.tester", started, status="ok" if passed else "error", metadata={"passed": passed, "command": state["test_command"]})
        if passed:
            if verbose:
                print(f"[Tester | {sandbox.name}] PASSED: {state['test_command']}")
            _emit("testing", f"Tests passed: {state['test_command']}", {"passed": True})
            return {"tests_passed": True, "final_answer": f"{state['final_answer']}\n\n[Verified: `{state['test_command']}` passed in {sandbox.name}]".strip()}
        retries = state["test_retries"] + 1
        if verbose:
            print(f"[Tester | {sandbox.name}] FAILED (retry {retries}/{state['max_test_retries']})")
        _emit("testing", f"Tests failed (retry {retries}/{state['max_test_retries']}).", {"passed": False, "retry": retries})
        if retries >= state["max_test_retries"]:
            return {"tests_passed": False, "test_retries": retries, "final_answer": f"Stopped: tests still failing after {retries} retry attempt(s).\n\nLast test output:\n{res.format()}"}
        return {"tests_passed": False, "test_retries": retries, "messages": [{"role": "user", "content": f"Automated test check `{state['test_command']}` FAILED (attempt {retries}/{state['max_test_retries']}).\nFix the remaining issue and verify:\n\n{res.format()}"}]}

    def reviewer_node(state: Phase4State) -> dict[str, Any]:
        started = time.perf_counter()
        rounds = state["review_rounds"] + 1
        verdict = run_review(
            client=client,
            model=active_reviewer_model,
            repo_root=Path(state["repo_root"]),
            task=state["task"],
            plan=state["plan"],
            code_index=code_index,
        )
        approved = bool(verdict["approved"])
        issues = verdict["issues"]
        md = format_review_for_pr(approved, issues)
        _span("node.reviewer", started, status="ok" if approved else "error", metadata={"model": active_reviewer_model, "approved": approved, "issue_count": len(issues)})
        _emit(
            "review",
            f"Review {'approved' if approved else 'requested changes'} ({len(issues)} issue(s), round {rounds}/{state['max_review_rounds']}).",
            {"approved": approved, "issues": issues, "round": rounds},
        )
        if approved or rounds >= state["max_review_rounds"]:
            return {
                "review_rounds": rounds,
                "review_approved": approved,
                "review_issues": issues,
                "review_markdown": md,
            }
        feedback = (
            f"Code Reviewer requested changes (round {rounds}/{state['max_review_rounds']}):\n"
            f"{md}\n\nAddress the issues above and finish."
        )
        return {
            "review_rounds": rounds,
            "review_approved": False,
            "review_issues": issues,
            "review_markdown": md,
            "messages": [{"role": "user", "content": feedback}],
        }

    def after_coder(state: Phase4State) -> Literal["tools", "tester", "end"]:
        if state["messages"][-1].get("tool_calls"):
            return "tools" if state["iteration"] < state["max_iterations"] else "end"
        return "tester"

    def after_tester(state: Phase4State) -> Literal["reviewer", "coder", "end"]:
        if state["tests_passed"]:
            return "reviewer" if state["max_review_rounds"] > 0 else "end"
        return "coder" if state["test_retries"] < state["max_test_retries"] and state["iteration"] < state["max_iterations"] else "end"

    def after_reviewer(state: Phase4State) -> Literal["coder", "end"]:
        if state["review_approved"]:
            return "end"
        if state["review_rounds"] < state["max_review_rounds"] and state["iteration"] < state["max_iterations"]:
            return "coder"
        return "end"

    graph = StateGraph(Phase4State)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tools", tools_node)
    graph.add_node("tester", tester_node)
    graph.add_node("reviewer", reviewer_node)
    graph.add_edge(START, "planner")
    graph.add_edge("planner", "coder")
    graph.add_conditional_edges("coder", after_coder, {"tools": "tools", "tester": "tester", "end": END})
    graph.add_edge("tools", "coder")
    graph.add_conditional_edges("tester", after_tester, {"reviewer": "reviewer", "coder": "coder", "end": END})
    graph.add_conditional_edges("reviewer", after_reviewer, {"coder": "coder", "end": END})
    return graph.compile()


def run_phase4(
    client: OpenAI,
    model: str,
    repo_root: Path,
    task: str,
    test_command: str = "python -B -m unittest discover -v",
    sandbox_mode: str = "auto",
    code_index: CodeIndex | None = None,
    max_iterations: int = 20,
    max_test_retries: int = 3,
    max_review_rounds: int = 2,
    verbose: bool = True,
    on_event: EventCallback | None = None,
    planner_model: str | None = None,
    coder_model: str | None = None,
    reviewer_model: str | None = None,
    tracer: Any = None,
    mcp_client: Any = None,
) -> Phase4State:
    sandbox = create_sandbox(repo_root=repo_root, mode=sandbox_mode)
    index = code_index or CodeIndex()
    stats = index.index_repository_incremental(repo_root)
    if verbose:
        print(f"[RAG] {stats.summary()}")
        print(f"[Sandbox] Using {sandbox.name} (mode={sandbox_mode}).")
    if on_event is not None:
        on_event("indexing", f"{stats.summary()} (sandbox={sandbox.name}).", {"indexed_files": stats.indexed_files, "skipped_files": stats.skipped_files, "deleted_files": stats.deleted_files, "indexed_chunks": stats.indexed_chunks, "sandbox": sandbox.name})
    app = build_phase4_graph(
        client=client,
        model=model,
        code_index=index,
        sandbox=sandbox,
        verbose=verbose,
        on_event=on_event,
        planner_model=planner_model,
        coder_model=coder_model,
        reviewer_model=reviewer_model,
        tracer=tracer,
        mcp_client=mcp_client,
    )
    result = app.invoke({
        "task": task,
        "repo_root": str(repo_root.resolve()),
        "test_command": test_command,
        "plan": "",
        "messages": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "test_retries": 0,
        "max_test_retries": max_test_retries,
        "tests_passed": False,
        "review_rounds": 0,
        "max_review_rounds": max_review_rounds,
        "review_approved": False,
        "review_issues": [],
        "review_markdown": "",
        "final_answer": "",
    })
    result["diff"] = get_git_diff(repo_root)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 4")
    parser.add_argument("--repo", default="sample_repo")
    parser.add_argument("--task", required=True)
    parser.add_argument("--test-command", default="python -B -m unittest discover -v")
    parser.add_argument("--sandbox", choices=["auto", "docker", "local"], default="auto")
    args = parser.parse_args()
    client, model = build_client_from_env()
    print(run_phase4(client=client, model=model, repo_root=Path(args.repo), task=args.task, test_command=args.test_command, sandbox_mode=args.sandbox)["final_answer"])


if __name__ == "__main__":
    main()
