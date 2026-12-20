"""Phase 4: Isolated execution sandboxes (Docker + credential-stripped Local fallback).

Security principles:
- Never pass host API keys/tokens into the sandboxed subprocess or container.
- In Docker mode, disable networking (`--network none`) and cap CPU/memory.
- Enforce command timeouts and output truncation.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

MAX_OUTPUT_CHARS = 4000
DEFAULT_TIMEOUT_SEC = 20
SECRET_ENV_SUFFIXES = ("_KEY", "_TOKEN", "_SECRET", "_PASSWORD")


@dataclass(frozen=True)
class SandboxResult:
    """Result of executing a command inside a sandbox."""

    exit_code: int
    stdout: str
    stderr: str
    timed_out: bool = False

    def format(self) -> str:
        stdout = self.stdout[:MAX_OUTPUT_CHARS]
        if len(self.stdout) > MAX_OUTPUT_CHARS:
            stdout += "\n... [stdout truncated]"
        stderr = self.stderr[:MAX_OUTPUT_CHARS]
        if len(self.stderr) > MAX_OUTPUT_CHARS:
            stderr += "\n... [stderr truncated]"
        return (
            f"exit_code: {self.exit_code}\n"
            f"stdout:\n{stdout or '(empty)'}\n"
            f"stderr:\n{stderr or '(empty)'}"
        )


class Sandbox(Protocol):
    """Protocol implemented by DockerSandbox and LocalSandbox."""

    name: str

    def run(self, command: str, timeout: int = DEFAULT_TIMEOUT_SEC) -> SandboxResult: ...


def _sanitized_env() -> dict[str, str]:
    """Return a copy of os.environ with API keys/tokens/secrets stripped."""
    return {
        k: v
        for k, v in os.environ.items()
        if not k.upper().endswith(SECRET_ENV_SUFFIXES)
    }


class LocalSandbox:
    """Fallback sandbox when Docker is unavailable; strips secret env vars."""

    name = "local-sandbox"

    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root.resolve()

    def run(self, command: str, timeout: int = DEFAULT_TIMEOUT_SEC) -> SandboxResult:
        try:
            completed = subprocess.run(
                command,
                cwd=str(self.repo_root),
                shell=True,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                env=_sanitized_env(),
            )
            return SandboxResult(
                exit_code=completed.returncode,
                stdout=completed.stdout.strip(),
                stderr=completed.stderr.strip(),
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                exit_code=124,
                stdout="",
                stderr=f"Command timed out after {timeout}s: {command}",
                timed_out=True,
            )


class DockerSandbox:
    """Isolated Docker container sandbox with --network none and resource caps."""

    name = "docker-sandbox"

    def __init__(
        self,
        repo_root: Path,
        image: str = "nova-sandbox:latest",
        memory_limit: str = "512m",
        cpus: str = "1.0",
    ) -> None:
        self.repo_root = repo_root.resolve()
        self.image = image
        self.memory_limit = memory_limit
        self.cpus = cpus

    def build_docker_args(self, command: str) -> list[str]:
        return [
            "docker",
            "run",
            "--rm",
            "--network",
            "none",
            "--memory",
            self.memory_limit,
            "--cpus",
            self.cpus,
            "-v",
            f"{self.repo_root}:/workspace",
            "-w",
            "/workspace",
            self.image,
            "sh",
            "-c",
            command,
        ]

    def run(self, command: str, timeout: int = DEFAULT_TIMEOUT_SEC) -> SandboxResult:
        args = self.build_docker_args(command)
        try:
            completed = subprocess.run(
                args,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
            )
            return SandboxResult(
                exit_code=completed.returncode,
                stdout=completed.stdout.strip(),
                stderr=completed.stderr.strip(),
            )
        except subprocess.TimeoutExpired:
            return SandboxResult(
                exit_code=124,
                stdout="",
                stderr=f"Docker command timed out after {timeout}s: {command}",
                timed_out=True,
            )


def is_docker_available() -> bool:
    """Return True if the docker CLI is installed and the daemon responds."""
    if not shutil.which("docker"):
        return False
    try:
        res = subprocess.run(
            ["docker", "info"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def create_sandbox(
    repo_root: Path,
    mode: str = "auto",
    image: str = "nova-sandbox:latest",
) -> Sandbox:
    """Create a DockerSandbox (when available) or fall back to LocalSandbox."""
    if mode == "docker":
        return DockerSandbox(repo_root=repo_root, image=image)
    if mode == "local":
        return LocalSandbox(repo_root=repo_root)
    if is_docker_available():
        return DockerSandbox(repo_root=repo_root, image=image)
    return LocalSandbox(repo_root=repo_root)
