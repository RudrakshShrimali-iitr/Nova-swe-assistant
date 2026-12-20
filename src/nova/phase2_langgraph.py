"""Phase 2: Rebuild Nova in LangGraph with Planner, Coder, and Tools nodes.

Demonstrates:
- Explicit typed State (`NovaState`) with message-list reducer (`operator.add`)
- Separation of concerns: Planner node (read-only) -> Coder node <-> Tools node
- Conditional edge routing (`should_continue`) with a hard `max_iterations` cap
- A new `write_file` tool (sandboxed to `repo_root`) so Nova can fix bugs
"""

from __future__ import annotations

import argparse
import json
import operator
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from openai import APIStatusError, OpenAI

from nova.phase1_agent import (
    TOOLS as PHASE1_TOOLS,
    _resolve_safe_path,
    build_client_from_env,
    dispatch_tool as phase1_dispatch,
    run_command,
)

PLANNER_SYSTEM_PROMPT = """You are Nova's Planner.
Given a software engineering task and the repository file list, produce a short,
concrete step-by-step plan (3-5 bullet points) for the Coder to execute.
Do NOT write code yet—only specify which files to inspect, what to change, and how to verify."""

CODER_SYSTEM_PROMPT = """You are Nova's Coder.
Follow the Planner's plan using your tools:
1. read_file: inspect files before editing.
2. write_file: write updated file contents inside the repository.
3. run_command: run tests or shell commands to verify your changes.

Always verify your fix by running the tests after editing, then give a concise final summary."""

WRITE_FILE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "write_file",
        "description": "Write or overwrite a UTF-8 text file inside the repository.",
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Relative path from the repository root (e.g., 'calculator.py').",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to write to the file.",
                },
            },
            "required": ["path", "content"],
        },
    },
}

PHASE2_TOOLS: list[dict[str, Any]] = [*PHASE1_TOOLS, WRITE_FILE_TOOL]


class NovaState(TypedDict):
    """Shared state passed between LangGraph nodes."""

    task: str
    repo_root: str
    plan: str
    messages: Annotated[list[dict[str, Any]], operator.add]
    iteration: int
    max_iterations: int
    final_answer: str


def write_file(repo_root: Path, path: str, content: str) -> str:
    """Safely write a file inside repo_root, blocking path traversal."""
    try:
        target = _resolve_safe_path(repo_root, path)
    except ValueError as exc:
        return f"Error: {exc}"

    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"Error writing file: {exc}"
    return f"Successfully wrote {len(content)} chars to {path}"


def dispatch_phase2_tool(repo_root: Path, name: str, raw_args: str) -> str:
    """Dispatch Phase 2 tools (read_file, run_command, write_file)."""
    if name == "write_file":
        try:
            args = json.loads(raw_args) if raw_args else {}
        except json.JSONDecodeError as exc:
            return f"Error: Invalid JSON arguments for write_file: {exc}"
        return write_file(
            repo_root=repo_root,
            path=str(args.get("path", "")),
            content=str(args.get("content", "")),
        )
    return phase1_dispatch(repo_root, name, raw_args)


def _msg_to_dict(msg: Any) -> dict[str, Any]:
    """Convert an OpenAI SDK message (or test stub) to a dict, preserving extra_content."""
    if hasattr(msg, "model_dump"):
        return msg.model_dump(exclude_none=True)
    entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
    if getattr(msg, "tool_calls", None):
        entry["tool_calls"] = [
            {
                "id": tc.id,
                "type": "function",
                "function": {
                    "name": tc.function.name,
                    "arguments": tc.function.arguments,
                },
            }
            for tc in msg.tool_calls
        ]
    return entry


def build_graph(client: OpenAI, model: str, verbose: bool = True):
    """Build and compile the Phase 2 LangGraph (Planner -> Coder <-> Tools)."""

    def planner_node(state: NovaState) -> dict[str, Any]:
        repo_root = Path(state["repo_root"])
        files_listing = run_command(repo_root, "dir /b")
        try:
            response = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": PLANNER_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": f"Task: {state['task']}\n\nFiles in repo:\n{files_listing}",
                    },
                ],
            )
        except APIStatusError as exc:
            raise RuntimeError(
                f"Planner API error {exc.status_code}: {exc.response.text}"
            ) from exc

        plan_text = response.choices[0].message.content or "1. Inspect repo and tests."
        if verbose:
            print(f"\n[Planner] Plan:\n{plan_text}\n")

        return {
            "plan": plan_text,
            "messages": [
                {"role": "system", "content": CODER_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": f"Task: {state['task']}\n\nPlan to follow:\n{plan_text}",
                },
            ],
        }

    def coder_node(state: NovaState) -> dict[str, Any]:
        next_iter = state["iteration"] + 1
        try:
            response = client.chat.completions.create(
                model=model,
                messages=state["messages"],
                tools=PHASE2_TOOLS,
                tool_choice="auto",
            )
        except APIStatusError as exc:
            raise RuntimeError(
                f"Coder API error {exc.status_code}: {exc.response.text}"
            ) from exc

        msg = response.choices[0].message
        assistant_entry = _msg_to_dict(msg)
        has_tools = bool(assistant_entry.get("tool_calls"))

        if not has_tools and verbose:
            print(f"[Coder Iter {next_iter}/{state['max_iterations']}] Final answer reached.")

        update: dict[str, Any] = {
            "messages": [assistant_entry],
            "iteration": next_iter,
        }
        if not has_tools:
            update["final_answer"] = assistant_entry.get("content", "")
        elif next_iter >= state["max_iterations"]:
            update["final_answer"] = (
                f"Stopped: reached max_iterations ({state['max_iterations']}) without finishing."
            )
        return update

    def tools_node(state: NovaState) -> dict[str, Any]:
        repo_root = Path(state["repo_root"])
        last_msg = state["messages"][-1]
        tool_calls = last_msg.get("tool_calls", [])
        tool_messages: list[dict[str, Any]] = []

        for tc in tool_calls:
            fn = tc["function"]
            if verbose:
                print(
                    f"[Tools Iter {state['iteration']}/{state['max_iterations']}] "
                    f"-> {fn['name']}({fn['arguments'][:120]})"
                )
            result = dispatch_phase2_tool(repo_root, fn["name"], fn["arguments"])
            tool_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": result,
                }
            )
        return {"messages": tool_messages}

    def should_continue(state: NovaState) -> Literal["tools", "end"]:
        last_msg = state["messages"][-1]
        if last_msg.get("tool_calls") and state["iteration"] < state["max_iterations"]:
            return "tools"
        return "end"

    graph = StateGraph(NovaState)
    graph.add_node("planner", planner_node)
    graph.add_node("coder", coder_node)
    graph.add_node("tools", tools_node)

    graph.add_edge(START, "planner")
    graph.add_edge("planner", "coder")
    graph.add_conditional_edges(
        "coder",
        should_continue,
        {"tools": "tools", "end": END},
    )
    graph.add_edge("tools", "coder")

    return graph.compile()


def run_phase2(
    client: OpenAI,
    model: str,
    repo_root: Path,
    task: str,
    max_iterations: int = 10,
    verbose: bool = True,
) -> NovaState:
    """Invoke the compiled Phase 2 LangGraph and return the final state."""
    app = build_graph(client=client, model=model, verbose=verbose)
    initial_state: NovaState = {
        "task": task,
        "repo_root": str(repo_root.resolve()),
        "plan": "",
        "messages": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "final_answer": "",
    }
    return app.invoke(initial_state)


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 2: LangGraph Planner + Coder")
    parser.add_argument("--repo", default="sample_repo", help="Path to target repository")
    parser.add_argument("--task", required=True, help="Task for the agent")
    parser.add_argument("--max-iterations", type=int, default=10, help="Max coder iterations")
    args = parser.parse_args()

    client, model = build_client_from_env()
    final_state = run_phase2(
        client=client,
        model=model,
        repo_root=Path(args.repo),
        task=args.task,
        max_iterations=args.max_iterations,
    )
    print("\n=== Nova Phase 2 Final Response ===\n")
    print(final_state["final_answer"])


if __name__ == "__main__":
    main()
