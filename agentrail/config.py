from __future__ import annotations

import json
from functools import lru_cache
from typing import Literal

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class TenantConfig(BaseModel):
    """Per-tenant limits. Loaded from AGENTRAIL_TENANTS (JSON) in this demo; a DB table in prod."""

    tenant_id: str
    api_key: str
    monthly_budget_usd: float = 25.0
    run_budget_usd: float = 0.50
    requests_per_minute: int = 30
    allowed_agents: list[str] = Field(default_factory=lambda: ["knowledge", "index_advisor"])


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AGENTRAIL_", env_file=".env", extra="ignore")

    runtime: Literal["temporal", "local"] = "local"
    temporal_address: str = "localhost:7233"
    temporal_namespace: str = "default"
    task_queue: str = "agentrail"

    database_url: str | None = None  # postgresql://user:pass@host/db
    target_database_url: str | None = None  # DB the index advisor inspects
    redis_url: str | None = None

    llm_provider: Literal["anthropic", "openai", "fake"] = "fake"
    llm_model: str = "claude-sonnet-5-5"
    llm_fallback_models: list[str] = Field(default_factory=list)
    embedding_provider: Literal["openai", "hashing"] = "hashing"

    approval_timeout_seconds: int = 60 * 60 * 24
    tenants_json: str = Field(
        default=json.dumps(
            [{"tenant_id": "acme", "api_key": "dev-acme-key"},
             {"tenant_id": "globex", "api_key": "dev-globex-key"}]
        ),
        alias="AGENTRAIL_TENANTS",
    )

    @model_validator(mode="after")
    def _fake_model_label(self) -> Settings:
        # Keep cost/trace labels honest when running keyless.
        if self.llm_provider == "fake" and "llm_model" not in self.model_fields_set:
            self.llm_model = "fake"
        return self

    def tenants(self) -> dict[str, TenantConfig]:
        items = [TenantConfig(**t) for t in json.loads(self.tenants_json)]
        return {t.api_key: t for t in items}


@lru_cache
def get_settings() -> Settings:
    return Settings()
