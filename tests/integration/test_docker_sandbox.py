"""Real Docker sandbox integration tests (run with: pytest -m docker -v)."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

from nova.phase4_sandbox import DockerSandbox

pytestmark = pytest.mark.docker


def test_docker_sandbox_runs_python_tests(tmp_path: Path) -> None:
    (tmp_path / "math_mod.py").write_text("def add(a, b):\n    return a + b\n", encoding="utf-8")
    (tmp_path / "test_math_mod.py").write_text(
        "from math_mod import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        encoding="utf-8",
    )

    sandbox = DockerSandbox(tmp_path)
    res = sandbox.run("pytest -q")
    assert res.exit_code == 0, res.format()
    assert "1 passed" in res.stdout


def test_docker_sandbox_blocks_network_access(tmp_path: Path) -> None:
    sandbox = DockerSandbox(tmp_path)
    res = sandbox.run(
        "python -c \"import urllib.request; urllib.request.urlopen('https://example.com', timeout=3)\""
    )
    assert res.exit_code != 0


def test_docker_sandbox_blocks_writes_outside_workspace(tmp_path: Path) -> None:
    sandbox = DockerSandbox(tmp_path)
    res = sandbox.run("touch /etc/nova_escape_test")
    assert res.exit_code != 0


def test_docker_sandbox_stops_fork_bomb_with_pids_limit(tmp_path: Path) -> None:
    sandbox = DockerSandbox(tmp_path)
    # Attempts to spawn 120 child processes; --pids-limit 64 stops it cleanly.
    res = sandbox.run(
        "python -c \"import os, sys\n"
        "children = []\n"
        "try:\n"
        "    for _ in range(120):\n"
        "        pid = os.fork()\n"
        "        if pid == 0:\n"
        "            import time; time.sleep(2); os._exit(0)\n"
        "        children.append(pid)\n"
        "except BlockingIOError:\n"
        "    print('PID_LIMIT_HIT')\n"
        "    sys.exit(0)\n"
        "except OSError:\n"
        "    print('PID_LIMIT_HIT')\n"
        "    sys.exit(0)\n"
        "finally:\n"
        "    for p in children:\n"
        "        try: os.waitpid(p, 0)\n"
        "        except OSError: pass\n"
        "sys.exit(1)\n\"",
        timeout=15,
    )
    assert res.exit_code == 0 and "PID_LIMIT_HIT" in res.stdout, res.format()


def test_docker_sandbox_leaves_no_containers_behind() -> None:
    ps = subprocess.run(
        ["docker", "ps", "-a", "--filter", "ancestor=nova-sandbox:latest", "--format", "{{.ID}}"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ps.stdout.strip() == ""
