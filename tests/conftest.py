"""Global pytest fixtures keeping unit tests isolated from local .env services."""

from __future__ import annotations

import pytest


@pytest.fixture(autouse=True)
def _isolate_unit_tests_from_external_services(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NOVA_QDRANT_URL", "")
    monkeypatch.setenv("NOVA_REDIS_URL", "")
