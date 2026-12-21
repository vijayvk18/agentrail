"""Build concrete dependencies from settings (one place, used by API, worker and evals)."""

from __future__ import annotations

from dataclasses import dataclass

from agentrail.config import Settings
from agentrail.guardrails.limits import InMemoryLimits, Limits, RedisLimits
from agentrail.llm.providers import LLMProvider, build_provider
from agentrail.rag.embeddings import build_embedder
from agentrail.rag.store import InMemoryStore, KnowledgeStore, PgVectorStore
from agentrail.tools.builtin import registry
from agentrail.tools.database import DatabaseInspector, FakeInspector, PostgresInspector
from agentrail.tools.registry import ToolRegistry


@dataclass
class Deps:
    llm: LLMProvider
    registry: ToolRegistry
    knowledge: KnowledgeStore
    database: DatabaseInspector
    limits: Limits


async def build_deps(settings: Settings) -> Deps:
    embedder = build_embedder(settings.embedding_provider)
    if settings.database_url:
        import asyncpg

        pool = await asyncpg.create_pool(settings.database_url, min_size=1, max_size=10)
        knowledge: KnowledgeStore = PgVectorStore(pool, embedder)
    else:
        knowledge = InMemoryStore(embedder)

    if settings.target_database_url:
        import asyncpg

        target = await asyncpg.create_pool(settings.target_database_url, min_size=1, max_size=4)
        database: DatabaseInspector = PostgresInspector(target)
    else:
        database = FakeInspector()

    limits: Limits = RedisLimits(settings.redis_url) if settings.redis_url else InMemoryLimits()
    return Deps(
        llm=build_provider(settings.llm_provider, settings.llm_fallback_models),
        registry=registry,
        knowledge=knowledge,
        database=database,
        limits=limits,
    )
