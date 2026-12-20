"""Phase 4: Sandboxed execution + autonomous test-debug loop with retry caps.

Graph topology:
  START -> planner -> coder <-> tools
                        |
                        v (when coder finishes editing)
                      tester --(fail & retries < max)--> coder
                        |
                        +--(pass or retries exhausted)--> END
"""

from __future__ import annotations

import argparse
import json
import operator
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import APIStatusError, OpenAI

from nova.phase1_agent import build_client_from_env, read_file
from nova.phase2_langgraph import PLANNER_SYSTEM_PROMPT, _msg_to_dict, write_file
from nova.phase3_agent import PHASE3_CODER_PROMPT, PHASE3_TOOLS
from nova.phase3_rag import CodeIndex, format_search_results
from nova.phase4_sandbox import Sandbox, create_sandbox


class Phase4State(TypedDict):
    """Shared LangGraph state including test-debug retry tracking."""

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
    final_answer: str


def build_phase4_graph(
    client: OpenAI,
    model: str,
    code_index: CodeIndex,
    sandbox: Sandbox,
    verbose: bool = True,
):
    """Build Phase 4 LangGraph with sandboxed tools and autonomous tester loop."""

    def planner_node(state: Phase4State) -> dict[str, Any]:
        files_res = sandbox.run("dir /b" if sandbox.name == "local-sandbox" else "ls -la")
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Task: {state['task']}\n\nFiles in repo:\n{files_res.stdout}",
                    },
                ],
            )
        except APIStatusError as exc:
            raise RuntimeError(
                f"Planner API error {exc.status_code}: {exc.response.text}"
            ) from exc

        plan_text = response.choices[0].message.content or "1. Search code, fix bug, verify tests."
        if verbose:
            print(f"\n[Planner] Plan:\n{plan_text}\n")

        return {
            "plan": plan_text,
            "messages": [
                {"role": "system", "content": PHASE3_CODER_PROMPT},
                {
                    "role": "user",
                    "content": f"Task: {state['task']}\n\nPlan to follow:\n{plan_text}",
                },
            ],
        }

    def coder_node(state: Phase4State) -> dict[str, Any]:
        next_iter = state["iteration"] + 1
        try:
            response = client.chat.completions.create(
                model=model,
                messages=state["messages"],
                tools=PHASE3_TOOLS,
                tool_choice="auto",
            )
        except APIStatusError as exc:
            raise RuntimeError(
                f"Coder API error {exc.status_code}: {exc.response.text}"
            ) from exc

        msg = response.choices[0].message
        assistant_entry = _msg_to_dict(msg)
        has_tools = bool(assistant_entry.get("tool_calls"))

        update: dict[str, Any] = {
            "messages": [assistant_entry],
            "iteration": next_iter,
        }
        if not has_tools:
            update["final_answer"] = assistant_entry.get("content", "")
        elif next_iter >= state["max_iterations"]:
            update["final_answer"] = (
                f"Stopped: reached max_iterations ({state['max_iterations']})."
            )
        return update

    def tools_node(state: Phase4State) -> dict[str, Any]:
        repo_root = Path(state["repo_root"])
        last_msg = state["messages"][-1]
        tool_calls = last_msg.get("tool_calls", [])
        tool_messages: list[dict[str, Any]] = []

        for tc in tool_calls:
            fn = tc["function"]
            name = fn["name"]
            raw_args = fn["arguments"]
            if verbose:
                print(
                    f"[Tools Iter {state['iteration']}/{state['max_iterations']} | {sandbox.name}] "
                    f"-> {name}({raw_args[:120]})"
                )
            try:
                args = json.loads(raw_args) if raw_args else {}
            except json.JSONDecodeError as exc:
                result = f"Error: Invalid JSON arguments for {name}: {exc}"
            else:
                if name == "read_file":
                    result = read_file(
                        repo_root=repo_root,
                        path=str(args.get("path", "")),
                        start_line=args.get("start_line"),
                        end_line=args.get("end_line"),
                    )
                elif name == "write_file":
                    result = write_file(
                        repo_root=repo_root,
                        path=str(args.get("path", "")),
                        content=str(args.get("content", "")),
                    )
                elif name == "run_command":
                    result = sandbox.run(str(args.get("command", ""))).format()
                elif name == "search_code":
                    hits = code_index.search(
                        query=str(args.get("query", "")),
                        limit=int(args.get("limit", 3)),
                    )
                    result = format_search_results(hits)
                else:
                    result = f"Error: Unknown tool '{name}'"

            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )
        return {"messages": tool_messages}

    def tester_node(state: Phase4State) -> dict[str, Any]:
        res = sandbox.run(state["test_command"])
        passed = res.exit_code == 0

        if passed:
            if verbose:
                print(f"[Tester | {sandbox.name}] PASSED: {state['test_command']}")
            return {
                "tests_passed": True,
                "final_answer": (
                    f"{state['final_answer']}\n\n[Verified: `{state['test_command']}` passed in {sandbox.name}]"
                ).strip(),
            }

        retries = state["test_retries"] + 1
        if verbose:
            print(
                f"[Tester | {sandbox.name}] FAILED (retry {retries}/{state['max_test_retries']})"
            )

        if retries >= state["max_test_retries"]:
            return {
                "tests_passed": False,
                "test_retries": retries,
                "final_answer": (
                    f"Stopped: tests still failing after {retries} retry attempt(s).\n\n"
                    f"Last test output:\n{res.format()}"
                ),
            }

        feedback = (
            f"Automated test check `{state['test_command']}` FAILED "
            f"(attempt {retries}/{state['max_test_retries']}).\n"
            f"Fix the remaining issue and verify:\n\n{res.format()}"
        )
        return {
            "tests_passed": False,
            "test_retries": retries,
            "messages": [{"role": "user", "content": feedback}],
        }

    def after_coder(state: Phase4State) -> Literal["tools", "tester", "end"]:
        last_msg = state["messages"][-1]
        if last_msg.get("tool_calls"):
            if state["iteration"] < state["max_iterations"]:
                return "tools"
            return "end"
        return "tester"

    def after_tester(state: Phase4State) -> Literal["coder", "end"]:
        if state["tests_passed"]:
            return "end"
        if state["test_retries"] < state["max_test_retries"] and state["iteration"] < state["max_iterations"]:
            return "coder"
        return "end"

    graph = StateGraph(Phase4State)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tools", tools_node)
    graph.add_node("tester", tester_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "coder")
    graph.add_conditional_edges(
        "coder",
        after_coder,
        {"tools": "tools", "tester": "tester", "end": END},
    )
    graph.add_edge("tools", "coder")
    graph.add_conditional_edges(
        "tester",
        after_tester,
        {"coder": "coder", "end": END},
    )
    return graph.compile()


def run_phase4(
    client: OpenAI,
    model: str,
    repo_root: Path,
    task: str,
    test_command: str = "python -B -m unittest discover -v",
    sandbox_mode: str = "auto",
    code_index: CodeIndex | None = None,
    max_iterations: int = 12,
    max_test_retries: int = 3,
    verbose: bool = True,
) -> Phase4State:
    """Index repo_root, create sandbox, and run Phase 4 test-debug LangGraph."""
    sandbox = create_sandbox(repo_root=repo_root, mode=sandbox_mode)
    index = code_index or CodeIndex()
    chunk_count = index.index_repository(repo_root)
    if verbose:
        print(f"[RAG] Indexed {chunk_count} Tree-sitter AST chunks.")
        print(f"[Sandbox] Using {sandbox.name} (mode={sandbox_mode}).")

    app = build_phase4_graph(
        client=client,
        model=model,
        code_index=index,
        sandbox=sandbox,
        verbose=verbose,
    )
    initial_state: Phase4State = {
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
        "final_answer": "",
    }
    return app.invoke(initial_state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 4: Sandboxed Test-Debug Loop")
    parser.add_argument("--repo", default="sample_repo", help="Path to target repository")
    parser.add_argument("--task", required=True, help="Task for the agent")
    parser.add_argument(
        "--test-command",
        default="python -B -m unittest discover -v",
        help="Command executed by the tester node",
    )
    parser.add_argument(
        "--sandbox",
        choices=["auto", "docker", "local"],
        default="auto",
        help="Sandbox backend (auto uses Docker when available, else credential-stripped local)",
    )
    parser.add_argument("--max-iterations", type=int, default=12)
    parser.add_argument("--max-test-retries", type=int, default=3)
    args = parser.parse_args()

    client, model = build_client_from_env()
    final_state = run_phase4(
        client=client,
        model=model,
        repo_root=Path(args.repo),
        task=args.task,
        test_command=args.test_command,
        sandbox_mode=args.sandbox,
        max_iterations=args.max_iterations,
        max_test_retries=args.max_test_retries,
    )
    print("\n=== Nova Phase 4 Final Response ===\n")
    print(final_state["final_answer"])


if __name__ == "__main__":
    main()
