"""Backward-compatible re-export for `uvicorn nova.phase6_api:app`."""

from nova.api.main import app, create_app
from nova.api.schemas import JobCreateRequest

__all__ = ["JobCreateRequest", "app", "create_app"]
