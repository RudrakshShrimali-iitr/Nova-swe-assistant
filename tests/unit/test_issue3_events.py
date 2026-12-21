"""Unit & integration tests for Issue #3: JobEvent persistence, lifecycle timestamps, /logs, & SSE."""

import time
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from nova.api.main import create_app
from nova.api.schemas import JobCreateRequest
from nova.db.events import list_job_events, record_job_event
from nova.db.models import JobRecord
from nova.db.session import create_session_factory
from nova.phase3_rag import CodeIndex
from nova.phase4_agent import run_phase4


class _TinyEmbedder:
    dense_dim = 4

    def embed_dense(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_sparse(self, texts: list[str]) -> list[tuple[list[int], list[float]]]:
        return [([0], [1.0]) for _ in texts]


def test_job_event_persistence_and_incremental_listing(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'events.db').as_posix()}"
    sf = create_session_factory(db_url)
    with sf() as db:
        job = JobRecord(repo_root="sample", task="demo", status="queued")
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id

    ev1 = record_job_event(sf, job_id, "queued", "Queued job")
    ev2 = record_job_event(sf, job_id, "planning", "Plan ready", {"steps": 3})
    assert ev1 is not None and ev2 is not None

    all_evs = list_job_events(sf, job_id)
    assert [e["step"] for e in all_evs] == ["queued", "planning"]
    assert all_evs[1]["data"] == {"steps": 3}

    since_first = list_job_events(sf, job_id, after_id=ev1.id)
    assert len(since_first) == 1
    assert since_first[0]["step"] == "planning"


def test_phase4_emits_live_per_node_events(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("def ok(): return True\n", encoding="utf-8")
    (tmp_path / "test_calc.py").write_text(
        "import unittest\nfrom calc import ok\n"
        "class T(unittest.TestCase):\n"
        "    def test_ok(self): self.assertTrue(ok())\n",
        encoding="utf-8",
    )

    events: list[tuple[str, str]] = []
    responses = [
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="1. Check code.", tool_calls=None))]),
        SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content="",
                        tool_calls=[
                            SimpleNamespace(
                                id="t1",
                                function=SimpleNamespace(name="read_file", arguments='{"path": "calc.py"}'),
                            )
                        ],
                    )
                )
            ]
        ),
        SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="All good.", tool_calls=None))]),
    ]

    fake_client = SimpleNamespace(
        chat=SimpleNamespace(
            completions=SimpleNamespace(create=lambda **_kw: responses.pop(0))
        )
    )

    state = run_phase4(
        client=fake_client,  # type: ignore[arg-type]
        model="fake",
        repo_root=tmp_path,
        task="Verify",
        test_command="python -B -m unittest discover -v",
        sandbox_mode="local",
        code_index=CodeIndex(embedder=_TinyEmbedder()),
        verbose=False,
        on_event=lambda step, msg, _data: events.append((step, msg)),
    )

    assert state["tests_passed"] is True
    steps = [s for s, _ in events]
    assert "indexing" in steps
    assert "planning" in steps
    assert "coding" in steps
    assert "tools" in steps
    assert "testing" in steps


def test_api_logs_and_sse_events_stream(tmp_path: Path) -> None:
    db_url = f"sqlite:///{(tmp_path / 'sse.db').as_posix()}"

    def fake_runner(_req: JobCreateRequest, on_event) -> dict:
        on_event("indexing", "Indexed 5 chunks.", {"chunks": 5})
        on_event("planning", "Plan created.", {"plan": "1. Fix bug"})
        on_event("testing", "Tests passed.", {"passed": True})
        return {
            "plan": "1. Fix bug",
            "tests_passed": True,
            "test_retries": 0,
            "final_answer": "Done.",
        }

    app = create_app(database_url=db_url, agent_runner=fake_runner)

    with TestClient(app) as client:
        created = client.post("/jobs", json={"repo_root": str(tmp_path), "task": "fix"})
        assert created.status_code == 202
        job_id = created.json()["id"]

        for _ in range(30):
            job = client.get(f"/jobs/{job_id}").json()
            if job["status"] in ("completed", "failed"):
                break
            time.sleep(0.05)

        assert job["status"] == "completed"
        assert job["started_at"] is not None
        assert job["finished_at"] is not None

        logs = client.get(f"/jobs/{job_id}/logs").json()
        steps = [e["step"] for e in logs]
        assert "queued" in steps
        assert "indexing" in steps
        assert "planning" in steps
        assert "testing" in steps
        assert "completed" in steps

        inc = client.get(f"/jobs/{job_id}/logs?after_id={logs[0]['id']}").json()
        assert len(inc) == len(logs) - 1

        sse_resp = client.get(f"/jobs/{job_id}/events")
        assert sse_resp.status_code == 200
        assert "text/event-stream" in sse_resp.headers["content-type"]
        assert "event: step" in sse_resp.text
        assert "event: job" in sse_resp.text
