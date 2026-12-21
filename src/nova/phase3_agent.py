"""Phase 3 Agent: LangGraph with search_code RAG tool."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

from langgraph.graph import END, START, StateGraph
from openai import OpenAI

from nova.phase1_agent import build_client_from_env, run_command
from nova.phase2_langgraph import CODER_SYSTEM_PROMPT, PHASE2_TOOLS, PLANNER_SYSTEM_PROMPT, NovaState, _msg_to_dict, dispatch_phase2_tool
from nova.phase3_rag import CodeIndex, format_search_results

SEARCH_CODE_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_code",
        "description": "Search indexed repository functions and classes using hybrid semantic + keyword (BM25) search.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Natural language description or exact symbol name."},
                "limit": {"type": "integer", "description": "Max code chunks to return (default 3)."},
            },
            "required": ["query"],
        },
    },
}

PHASE3_TOOLS: list[dict[str, Any]] = [*PHASE2_TOOLS, SEARCH_CODE_TOOL]
PHASE3_CODER_PROMPT = CODER_SYSTEM_PROMPT + "\n4. search_code: find relevant functions/classes via hybrid RAG before reading whole files."


def build_phase3_graph(client: OpenAI, model: str, code_index: CodeIndex, verbose: bool = True):
    def planner_node(state: NovaState) -> dict[str, Any]:
        files_listing = run_command(Path(state["repo_root"]), "dir /b")
        resp = client.chat.completions.create(model=model, messages=[{"role": "system", "content": PLANNER_SYSTEM_PROMPT}, {"role": "user", "content": f"Task: {state['task']}\n\nFiles in repo:\n{files_listing}"}])
        plan_text = resp.choices[0].message.content or "1. Search code and inspect tests."
        return {"plan": plan_text, "messages": [{"role": "system", "content": PHASE3_CODER_PROMPT}, {"role": "user", "content": f"Task: {state['task']}\n\nPlan to follow:\n{plan_text}"}]}

    def coder_node(state: NovaState) -> dict[str, Any]:
        next_iter = state["iteration"] + 1
        resp = client.chat.completions.create(model=model, messages=state["messages"], tools=PHASE3_TOOLS, tool_choice="auto")
        entry = _msg_to_dict(resp.choices[0].message)
        update: dict[str, Any] = {"messages": [entry], "iteration": next_iter}
        if not entry.get("tool_calls"):
            update["final_answer"] = entry.get("content", "")
        elif next_iter >= state["max_iterations"]:
            update["final_answer"] = f"Stopped: reached max_iterations ({state['max_iterations']})."
        return update

    def tools_node(state: NovaState) -> dict[str, Any]:
        repo_root = Path(state["repo_root"])
        msgs = []
        for tc in state["messages"][-1].get("tool_calls", []):
            fn = tc["function"]
            if fn["name"] == "search_code":
                args = json.loads(fn["arguments"]) if fn["arguments"] else {}
                result = format_search_results(code_index.search(str(args.get("query", "")), int(args.get("limit", 3))))
            else:
                result = dispatch_phase2_tool(repo_root, fn["name"], fn["arguments"])
            msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": result})
        return {"messages": msgs}

    def should_continue(state: NovaState) -> Literal["tools", "end"]:
        return "tools" if state["messages"][-1].get("tool_calls") and state["iteration"] < state["max_iterations"] else "end"

    g = StateGraph(NovaState)
    g.add_node("planner", planner_node)
    g.add_node("coder", coder_node)
    g.add_node("tools", tools_node)
    g.add_edge(START, "planner")
    g.add_edge("planner", "coder")
    g.add_conditional_edges("coder", should_continue, {"tools": "tools", "end": END})
    g.add_edge("tools", "coder")
    return g.compile()


def run_phase3(client: OpenAI, model: str, repo_root: Path, task: str, code_index: CodeIndex | None = None, max_iterations: int = 10, verbose: bool = True) -> NovaState:
    index = code_index or CodeIndex()
    index.index_repository(repo_root)
    return build_phase3_graph(client=client, model=model, code_index=index, verbose=verbose).invoke({"task": task, "repo_root": str(repo_root.resolve()), "plan": "", "messages": [], "iteration": 0, "max_iterations": max_iterations, "final_answer": ""})


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 3")
    parser.add_argument("--repo", default=".")
    parser.add_argument("--task", required=True)
    args = parser.parse_args()
    client, model = build_client_from_env()
    print(run_phase3(client=client, model=model, repo_root=Path(args.repo), task=args.task)["final_answer"])


if __name__ == "__main__":
    main()
