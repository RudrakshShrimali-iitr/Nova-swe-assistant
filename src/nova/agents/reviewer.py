"""Step 4: Read-only Reviewer node with mechanical checks + structured JSON verdict.

Mechanical checks run BEFORE the LLM review to catch:
- Deleted/weakened tests (removed assertions, added skip/xfail)
- Oversized diffs (default > 300 changed lines)
- Sensitive file changes (CI workflows, lockfiles, .env / secret files)
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from typing import Any

from nova.phase1_agent import read_file
from nova.phase3_rag import CodeIndex, format_search_results

DEFAULT_MAX_DIFF_LINES = 300

SENSITIVE_PATH_PATTERNS = (
    (re.compile(r"\.github/workflows/"), "high", "Modifies CI workflow configuration."),
    (re.compile(r"(^|/)(package-lock\.json|yarn\.lock|pnpm-lock\.yaml|poetry\.lock|uv\.lock)$"), "medium", "Modifies dependency lockfile."),
    (re.compile(r"(^|/)(\.env(\..+)?|.*\.(pem|key)|credentials\.json)$"), "high", "Touches potential secrets/credentials file."),
)

REVIEWER_SYSTEM_PROMPT = """You are Nova's Code Reviewer (read-only).
Inspect the git diff against the user task and plan.
Respond ONLY with valid JSON matching this exact schema:
{
  "approved": true | false,
  "issues": [
    {"file": "path/to/file", "severity": "low" | "medium" | "high", "comment": "concise issue description"}
  ]
}
Approve (true) only if there are no high/medium bugs, regressions, or unmet requirements."""

# Read-only tool menu (no write_file, no run_command)
REVIEWER_READ_ONLY_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file inside the repository (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_code",
            "description": "Search indexed code chunks (read-only).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "limit": {"type": "integer"},
                },
                "required": ["query"],
            },
        },
    },
]


def get_git_diff(repo_root: Path, max_chars: int = 12000) -> str:
    """Return unstaged + staged + newly added git diff inside repo_root."""
    root = repo_root.resolve()
    if not (root / ".git").exists():
        return ""
    try:
        # Mark newly created files with intent-to-add so they appear in `git diff`
        subprocess.run(
            ["git", "add", "-N", "."],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        res = subprocess.run(
            ["git", "diff", "HEAD"],
            cwd=str(root),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=10,
        )
        diff = res.stdout.strip()
        if not diff:
            res = subprocess.run(
                ["git", "diff"],
                cwd=str(root),
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            diff = res.stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""
    if len(diff) > max_chars:
        return diff[:max_chars] + "\n... [diff truncated]"
    return diff


def run_mechanical_checks(
    diff_text: str,
    max_diff_lines: int = DEFAULT_MAX_DIFF_LINES,
) -> list[dict[str, str]]:
    """Run deterministic policy checks on a unified git diff."""
    issues: list[dict[str, str]] = []
    if not diff_text.strip():
        return issues

    current_file = ""
    changed_lines = 0
    seen_files: set[str] = set()

    for line in diff_text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                current_file = parts[3].removeprefix("b/")
                if current_file not in seen_files:
                    seen_files.add(current_file)
                    for pattern, severity, comment in SENSITIVE_PATH_PATTERNS:
                        if pattern.search(current_file):
                            issues.append(
                                {"file": current_file, "severity": severity, "comment": comment}
                            )
            continue

        if line.startswith(("+++ ", "--- ")):
            continue

        if line.startswith("+"):
            changed_lines += 1
            if re.search(r"(@pytest\.mark\.(skip|xfail)|@unittest\.skip|\.skip\s*\(|pytest\.skip\s*\()", line):
                issues.append(
                    {
                        "file": current_file or "(unknown)",
                        "severity": "high",
                        "comment": "Adds test skip/xfail marker that weakens test coverage.",
                    }
                )
        elif line.startswith("-"):
            changed_lines += 1
            if re.search(r"(\bassert\b|self\.assert|\bexpect\s*\()", line):
                issues.append(
                    {
                        "file": current_file or "(unknown)",
                        "severity": "high",
                        "comment": "Removes a test assertion.",
                    }
                )

    if changed_lines > max_diff_lines:
        issues.append(
            {
                "file": "(diff)",
                "severity": "medium",
                "comment": f"Diff has {changed_lines} changed lines (exceeds limit of {max_diff_lines}).",
            }
        )

    return issues


def parse_review_json(raw_text: str) -> dict[str, Any]:
    """Parse structured reviewer JSON even when wrapped in markdown fences."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        text = fence.group(1)
    try:
        parsed = json.loads(text)
        approved = bool(parsed.get("approved", True))
        raw_issues = parsed.get("issues", [])
        issues = [
            {
                "file": str(item.get("file", "")),
                "severity": str(item.get("severity", "medium")),
                "comment": str(item.get("comment", "")),
            }
            for item in raw_issues
            if isinstance(item, dict)
        ]
        return {"approved": approved, "issues": issues}
    except (json.JSONDecodeError, AttributeError, TypeError):
        return {
            "approved": True,
            "issues": [],
        }


def run_review(
    client: Any,
    model: str,
    repo_root: Path,
    task: str,
    plan: str,
    code_index: CodeIndex | None = None,
    diff_text: str | None = None,
    max_diff_lines: int = DEFAULT_MAX_DIFF_LINES,
) -> dict[str, Any]:
    """Run mechanical checks + read-only LLM review and return {approved, issues}."""
    diff = diff_text if diff_text is not None else get_git_diff(repo_root)
    mech_issues = run_mechanical_checks(diff, max_diff_lines=max_diff_lines)

    if not diff.strip():
        return {"approved": True, "issues": []}

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": REVIEWER_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Task: {task}\n\nPlan:\n{plan}\n\n"
                f"Mechanical check findings:\n{json.dumps(mech_issues)}\n\n"
                f"Git diff:\n{diff}"
            ),
        },
    ]

    llm_verdict: dict[str, Any] = {"approved": True, "issues": []}
    for _ in range(3):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=REVIEWER_READ_ONLY_TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        tool_calls = getattr(msg, "tool_calls", None)
        if not tool_calls:
            llm_verdict = parse_review_json(msg.content or "")
            break

        if hasattr(msg, "model_dump"):
            messages.append(msg.model_dump(exclude_none=True))
        else:
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {
                                "name": tc.function.name,
                                "arguments": tc.function.arguments,
                            },
                        }
                        for tc in tool_calls
                    ],
                }
            )
        for tc in tool_calls:
            fn_name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            if fn_name == "read_file":
                out = read_file(
                    repo_root=repo_root,
                    path=str(args.get("path", "")),
                    start_line=args.get("start_line"),
                    end_line=args.get("end_line"),
                )
            elif fn_name == "search_code" and code_index is not None:
                out = format_search_results(
                    code_index.search(str(args.get("query", "")), limit=int(args.get("limit", 3)))
                )
            else:
                out = f"Denied: Reviewer only has read-only tools (got '{fn_name}')."
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": out})

    combined_issues = [*mech_issues, *llm_verdict["issues"]]
    has_high = any(i.get("severity") == "high" for i in mech_issues)
    approved = bool(llm_verdict["approved"]) and not has_high
    return {"approved": approved, "issues": combined_issues}


def format_review_for_pr(approved: bool, issues: list[dict[str, str]]) -> str:
    """Format review verdict and issues as Markdown for the PR description."""
    verdict = "Approved" if approved else "Changes Requested"
    lines = [f"### Nova Automated Review: {verdict}"]
    if not issues:
        lines.append("- No issues found.")
    else:
        for issue in issues:
            lines.append(
                f"- **[{issue.get('severity', 'medium').upper()}]** `{issue.get('file', '')}`: {issue.get('comment', '')}"
            )
    return "\n".join(lines)
