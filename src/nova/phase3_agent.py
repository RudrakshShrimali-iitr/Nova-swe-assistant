"""Phase 3 Agent: LangGraph (Planner -> Coder <-> Tools) with `search_code` RAG tool.

Reuses Phase 2's graph architecture and adds Qdrant hybrid search over Tree-sitter AST chunks.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from openai import APIStatusError, OpenAI

from nova.phase1_agent import build_client_from_env, run_command
from nova.phase2_langgraph import (
    CODER_SYSTEM_PROMPT,
    PHASE2_TOOLS,
    PLANNER_SYSTEM_PROMPT,
    NovaState,
    _msg_to_dict,
    dispatch_phase2_tool,
)
from nova.phase3_rag import CodeIndex, format_search_results

SEARCH_CODE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_code",
        "description": (
            "Search indexed repository functions and classes using hybrid semantic + keyword (BM25) search. "
            "Use this before read_file to locate relevant symbols without dumping whole files."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Natural language description or exact symbol/function name.",
                },
                "limit": {
                    "type": "integer",
                    "description": "Max code chunks to return (default 3).",
                },
            },
            "required": ["query"],
        },
    },
}

PHASE3_TOOLS: list[dict[str, Any]] = [*PHASE2_TOOLS, SEARCH_CODE_TOOL]

PHASE3_CODER_PROMPT = (
    CODER_SYSTEM_PROMPT
    + "\n4. search_code: find relevant functions/classes via hybrid RAG before reading whole files."
)


def build_phase3_graph(
    client: OpenAI,
    model: str,
    code_index: CodeIndex,
    verbose: bool = True,
):
    """Build Phase 3 LangGraph with `search_code` backed by Qdrant hybrid search."""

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

        plan_text = response.choices[0].message.content or "1. Search code and inspect tests."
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

    def coder_node(state: NovaState) -> dict[str, Any]:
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
            name = fn["name"]
            raw_args = fn["arguments"]
            if verbose:
                print(
                    f"[Tools Iter {state['iteration']}/{state['max_iterations']}] "
                    f"-> {name}({raw_args[:120]})"
                )
            if name == "search_code":
                try:
                    args = json.loads(raw_args) if raw_args else {}
                    results = code_index.search(
                        query=str(args.get("query", "")),
                        limit=int(args.get("limit", 3)),
                    )
                    result = format_search_results(results)
                except Exception as exc:
                    result = f"Error in search_code: {exc}"
            else:
                result = dispatch_phase2_tool(repo_root, name, raw_args)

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
    graph.add_conditional_edges("coder", should_continue, {"tools": "tools", "end": END})
    graph.add_edge("tools", "coder")
    return graph.compile()


def run_phase3(
    client: OpenAI,
    model: str,
    repo_root: Path,
    task: str,
    code_index: CodeIndex | None = None,
    max_iterations: int = 10,
    verbose: bool = True,
) -> NovaState:
    """Index repo_root into Qdrant and invoke the Phase 3 LangGraph agent."""
    index = code_index or CodeIndex()
    chunk_count = index.index_repository(repo_root)
    if verbose:
        print(f"[RAG] Indexed {chunk_count} Tree-sitter AST chunks into Qdrant.")

    app = build_phase3_graph(
        client=client,
        model=model,
        code_index=index,
        verbose=verbose,
    )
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
    parser = argparse.ArgumentParser(description="Nova Phase 3: LangGraph + Hybrid RAG")
    parser.add_argument("--repo", default=".", help="Path to target repository")
    parser.add_argument("--task", required=True, help="Task for the agent")
    parser.add_argument("--max-iterations", type=int, default=10, help="Max coder iterations")
    args = parser.parse_args()

    client, model = build_client_from_env()
    final_state = run_phase3(
        client=client,
        model=model,
        repo_root=Path(args.repo),
        task=args.task,
        max_iterations=args.max_iterations,
    )
    print("\n=== Nova Phase 3 Final Response ===\n")
    print(final_state["final_answer"])


if __name__ == "__main__":
    main()
