from __future__ import annotations

from pydantic import BaseModel, Field

from agentrail.guardrails.sql_guard import UnsafeSQLError, validate_create_index
from agentrail.tools.registry import ToolContext, ToolError, ToolRegistry

registry = ToolRegistry()


# --- knowledge -------------------------------------------------------------------
class SearchArgs(BaseModel):
    query: str = Field(description="Natural-language search query")
    k: int = Field(default=4, ge=1, le=10, description="Number of passages to return")


@registry.tool(
    "search_knowledge",
    "Hybrid (semantic + keyword) search over the tenant's knowledge base. Returns passages "
    "with chunk_id; cite chunk_ids in your answer as [chunk_id].",
    SearchArgs,
)
async def search_knowledge(ctx: ToolContext, args: SearchArgs):
    hits = await ctx.knowledge.search(ctx.tenant_id, args.query, args.k)
    return {"results": [h.model_dump() for h in hits]}


# --- database / index advisor -------------------------------------------------------
class SlowQueryArgs(BaseModel):
    limit: int = Field(default=5, ge=1, le=20)


@registry.tool(
    "list_slow_queries",
    "List the most expensive SELECT statements from pg_stat_statements (by total time).",
    SlowQueryArgs,
)
async def list_slow_queries(ctx: ToolContext, args: SlowQueryArgs):
    return {"queries": await ctx.database.slow_queries(args.limit)}


class ExplainArgs(BaseModel):
    sql: str = Field(description="A single SELECT/WITH statement; it is EXPLAINed, never run")


@registry.tool(
    "explain_query",
    "Return the Postgres query plan (EXPLAIN, FORMAT JSON) for a read-only query.",
    ExplainArgs,
)
async def explain_query(ctx: ToolContext, args: ExplainArgs):
    try:
        return {"plan": await ctx.database.explain(args.sql)}
    except UnsafeSQLError as e:
        raise ToolError(str(e)) from e


class IndexListArgs(BaseModel):
    table: str = Field(pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


@registry.tool("list_indexes", "List existing indexes on a table.", IndexListArgs)
async def list_indexes(ctx: ToolContext, args: IndexListArgs):
    return {"indexes": await ctx.database.indexes(args.table)}


class CreateIndexArgs(BaseModel):
    statement: str = Field(description="CREATE INDEX CONCURRENTLY ... statement")
    reason: str = Field(description="Evidence for the index: the query and plan it fixes")


@registry.tool(
    "create_index",
    "Create an index (CREATE INDEX CONCURRENTLY only). REQUIRES HUMAN APPROVAL: the run "
    "pauses until a reviewer approves or rejects.",
    CreateIndexArgs,
    risk="write",
)
async def create_index(ctx: ToolContext, args: CreateIndexArgs):
    try:
        validate_create_index(args.statement)
    except UnsafeSQLError as e:
        raise ToolError(str(e)) from e
    return await ctx.database.create_index(args.statement)
