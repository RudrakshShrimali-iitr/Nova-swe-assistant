"""Phase 1: Single agent with 2 tools (read_file, run_command) in a raw loop.

No agent framework is used here—just the OpenAI-compatible chat completions API,
two tool definitions, and a bounded while-loop.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import APIStatusError, OpenAI

MAX_FILE_CHARS = 8000
MAX_CMD_CHARS = 4000
DEFAULT_TIMEOUT_SEC = 15

SYSTEM_PROMPT = """You are Nova (Phase 1), a concise software engineering assistant.
You have two tools:
1. read_file: inspect files in the repository (prefer line ranges for large files).
2. run_command: execute shell commands in the repository root (e.g., run tests, list files).

Work step by step:
- First inspect the repo or run tests to observe the actual behavior.
- Read only the relevant files/lines you need.
- Stop and give a clear, accurate final answer as soon as you have verified the facts.
"""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a UTF-8 text file inside the repository, optionally by 1-based line range.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {
                        "type": "string",
                        "description": "Relative path from the repository root (e.g., 'calculator.py').",
                    },
                    "start_line": {
                        "type": "integer",
                        "description": "Optional 1-based start line (inclusive).",
                    },
                    "end_line": {
                        "type": "integer",
                        "description": "Optional 1-based end line (inclusive).",
                    },
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the repository root and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Command to execute (e.g., 'pytest -q' or 'dir').",
                    },
                },
                "required": ["command"],
            },
        },
    },
]


def _resolve_safe_path(repo_root: Path, rel_path: str) -> Path:
    """Resolve rel_path inside repo_root, rejecting any path traversal."""
    root = repo_root.resolve()
    target = (root / rel_path).resolve()
    if target != root and root not in target.parents:
        raise ValueError(f"Access denied: '{rel_path}' escapes repository root.")
    return target


def read_file(
    repo_root: Path,
    path: str,
    start_line: int | None = None,
    end_line: int | None = None,
) -> str:
    """Read a file inside repo_root with optional line slicing and output cap."""
    try:
        target = _resolve_safe_path(repo_root, path)
    except ValueError as exc:
        return f"Error: {exc}"

    if not target.exists():
        return f"Error: File not found: {path}"
    if not target.is_file():
        return f"Error: Not a regular file: {path}"

    try:
        lines = target.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"Error reading file: {exc}"

    start_idx = max(0, (start_line or 1) - 1)
    end_idx = len(lines) if end_line is None else min(len(lines), end_line)
    if start_idx >= end_idx and lines:
        return f"Error: Invalid line range {start_line}-{end_line} for file with {len(lines)} lines."

    numbered = [
        f"{idx + 1}: {line}"
        for idx, line in enumerate(lines[start_idx:end_idx], start=start_idx)
    ]
    content = "\n".join(numbered)
    if len(content) > MAX_FILE_CHARS:
        content = content[:MAX_FILE_CHARS] + "\n... [truncated]"
    return content or "[empty file]"


def run_command(
    repo_root: Path,
    command: str,
    timeout: int = DEFAULT_TIMEOUT_SEC,
) -> str:
    """Execute a shell command inside repo_root with timeout and output truncation."""
    try:
        completed = subprocess.run(
            command,
            cwd=str(repo_root.resolve()),
            shell=True,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"Error: Command timed out after {timeout}s: {command}"
    except OSError as exc:
        return f"Error running command: {exc}"

    stdout = completed.stdout.strip()
    stderr = completed.stderr.strip()
    if len(stdout) > MAX_CMD_CHARS:
        stdout = stdout[:MAX_CMD_CHARS] + "\n... [stdout truncated]"
    if len(stderr) > MAX_CMD_CHARS:
        stderr = stderr[:MAX_CMD_CHARS] + "\n... [stderr truncated]"

    return (
        f"exit_code: {completed.returncode}\n"
        f"stdout:\n{stdout or '(empty)'}\n"
        f"stderr:\n{stderr or '(empty)'}"
    )


def dispatch_tool(repo_root: Path, name: str, raw_args: str) -> str:
    """Parse tool arguments and invoke the corresponding local tool."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError as exc:
        return f"Error: Invalid JSON arguments for {name}: {exc}"

    if name == "read_file":
        return read_file(
            repo_root=repo_root,
            path=str(args.get("path", "")),
            start_line=args.get("start_line"),
            end_line=args.get("end_line"),
        )
    if name == "run_command":
        return run_command(
            repo_root=repo_root,
            command=str(args.get("command", "")),
        )
    return f"Error: Unknown tool '{name}'"


def run_agent(
    client: OpenAI,
    model: str,
    repo_root: Path,
    task: str,
    max_iterations: int = 10,
    verbose: bool = True,
) -> str:
    """Run the raw single-agent loop until a final answer or max_iterations."""
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": task},
    ]

    for iteration in range(1, max_iterations + 1):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
            )
        except APIStatusError as exc:
            raise RuntimeError(
                f"LLM API error {exc.status_code}: {exc.response.text}"
            ) from exc
        msg = response.choices[0].message

        if hasattr(msg, "model_dump"):
            # Preserve provider-specific fields (e.g., Gemini thought_signature on tool_calls)
            assistant_entry = msg.model_dump(exclude_none=True)
        else:
            assistant_entry = {
                "role": "assistant",
                "content": msg.content or "",
            }
            if msg.tool_calls:
                assistant_entry["tool_calls"] = [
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
        messages.append(assistant_entry)

        if not msg.tool_calls:
            if verbose:
                print(f"[Iter {iteration}/{max_iterations}] Final answer reached.")
            return msg.content or ""

        for tc in msg.tool_calls:
            if verbose:
                print(f"[Iter {iteration}/{max_iterations}] Tool -> {tc.function.name}({tc.function.arguments})")
            result = dispatch_tool(repo_root, tc.function.name, tc.function.arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result,
                }
            )

    return f"Stopped: reached max_iterations ({max_iterations}) without a final answer."


def build_client_from_env() -> tuple[OpenAI, str]:
    """Create an OpenAI-compatible client from .env / environment variables."""
    load_dotenv()
    base_url = os.getenv("NOVA_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    api_key = os.getenv("NOVA_API_KEY", "")
    model = os.getenv("NOVA_MODEL", "gemini-3.5-flash-lite")
    if not api_key:
        raise RuntimeError(
            "NOVA_API_KEY is not set. Copy .env.example to .env and add a free API key "
            "(Google AI Studio Gemini, Groq, or 'ollama' for local Ollama)."
        )
    return OpenAI(base_url=base_url, api_key=api_key), model


def main() -> None:
    parser = argparse.ArgumentParser(description="Nova Phase 1: Raw single-agent loop")
    parser.add_argument("--repo", default="sample_repo", help="Path to target repository")
    parser.add_argument("--task", required=True, help="Task for the agent")
    parser.add_argument("--max-iterations", type=int, default=10, help="Max agent loop iterations")
    args = parser.parse_args()

    client, model = build_client_from_env()
    answer = run_agent(
        client=client,
        model=model,
        repo_root=Path(args.repo),
        task=args.task,
        max_iterations=args.max_iterations,
    )
    print("\n=== Nova Final Response ===\n")
    print(answer)


if __name__ == "__main__":
    main()
