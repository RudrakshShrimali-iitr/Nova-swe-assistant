"""Centralized settings powered by pydantic-settings."""

from __future__ import annotations

from openai import OpenAI
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables and .env."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    nova_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    nova_api_key: str = ""
    nova_model: str = "gemini-3.5-flash-lite"

    # Per-role model overrides (blank falls back to nova_model)
    planner_model: str = ""
    coder_model: str = ""
    reviewer_model: str = ""
    llm_fallbacks: str = ""
    max_job_cost_usd: float = 0.50

    nova_database_url: str = "sqlite:///./nova_jobs.db"
    nova_redis_url: str = ""
    nova_qdrant_url: str = ""

    nova_require_auth: bool = False
    nova_allow_local_repo: bool = True
    nova_strict_sandbox: bool = False
    nova_allowed_origins: str = "http://localhost:3000,http://127.0.0.1:3000"

    @property
    def database_url(self) -> str:
        return self.nova_database_url

    @property
    def require_auth(self) -> bool:
        return self.nova_require_auth

    @property
    def allow_local_repo(self) -> bool:
        return self.nova_allow_local_repo

    @property
    def strict_sandbox(self) -> bool:
        return self.nova_strict_sandbox

    @property
    def allowed_origins(self) -> list[str]:
        return [o.strip() for o in self.nova_allowed_origins.split(",") if o.strip()]

    @property
    def fallback_models(self) -> list[str]:
        return [m.strip() for m in self.llm_fallbacks.split(",") if m.strip()]

    @property
    def resolved_planner_model(self) -> str:
        return self.planner_model.strip() or self.nova_model

    @property
    def resolved_coder_model(self) -> str:
        return self.coder_model.strip() or self.nova_model

    @property
    def resolved_reviewer_model(self) -> str:
        return self.reviewer_model.strip() or self.nova_model


def get_settings() -> Settings:
    return Settings()


def build_client_from_env() -> tuple[OpenAI, str]:
    """Create an OpenAI-compatible client from .env / environment variables."""
    settings = get_settings()
    if not settings.nova_api_key:
        raise RuntimeError(
            "NOVA_API_KEY is not set. Copy .env.example to .env and add a free API key "
            "(Google AI Studio Gemini, Groq, or 'ollama' for local Ollama)."
        )
    return OpenAI(base_url=settings.nova_base_url, api_key=settings.nova_api_key), settings.nova_model
