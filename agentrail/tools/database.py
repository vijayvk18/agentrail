"""Database access for the index-advisor agent.

`PostgresInspector` uses a dedicated low-privilege role and runs every read in a
READ ONLY transaction with a statement timeout. `FakeInspector` simulates a schema
with realistic EXPLAIN output so tests and evals run without Postgres.
"""

from __future__ import annotations

import json
import re
from typing import Any, Protocol

from agentrail.guardrails.sql_guard import validate_create_index, validate_readonly_query


class DatabaseInspector(Protocol):
    async def slow_queries(self, limit: int) -> list[dict[str, Any]]: ...
    async def explain(self, sql: str) -> Any: ...
    async def indexes(self, table: str) -> list[dict[str, Any]]: ...
    async def create_index(self, statement: str) -> dict[str, Any]: ...


class PostgresInspector:
    def __init__(self, pool, statement_timeout_ms: int = 5000):
        self.pool, self.timeout = pool, statement_timeout_ms

    async def _read(self, sql: str, *args):
        async with self.pool.acquire() as conn, conn.transaction(readonly=True):
            await conn.execute(f"SET LOCAL statement_timeout = {int(self.timeout)}")
            return await conn.fetch(sql, *args)

    async def slow_queries(self, limit: int) -> list[dict[str, Any]]:
        rows = await self._read(
            """SELECT query, calls, round(mean_exec_time::numeric, 2) AS mean_ms,
                      round(total_exec_time::numeric, 2) AS total_ms, rows
               FROM pg_stat_statements
               WHERE query ILIKE 'select%' AND query NOT ILIKE '%pg_stat%'
               ORDER BY total_exec_time DESC LIMIT $1""",
            limit,
        )
        return [dict(r) for r in rows]

    async def explain(self, sql: str) -> Any:
        safe = validate_readonly_query(sql)
        # pg_stat_statements normalises literals to $1..$n; EXPLAIN them as generic plans.
        if re.search(r"\$\d+", safe):
            rows = await self._read(f"EXPLAIN (FORMAT JSON, GENERIC_PLAN) {safe}")
        else:
            rows = await self._read(f"EXPLAIN (FORMAT JSON) {safe}")
        plan = rows[0][0]
        return json.loads(plan) if isinstance(plan, str) else plan

    async def indexes(self, table: str) -> list[dict[str, Any]]:
        rows = await self._read(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = $1", table
        )
        return [dict(r) for r in rows]

    async def create_index(self, statement: str) -> dict[str, Any]:
        parsed = validate_create_index(statement)
        # CONCURRENTLY cannot run inside a transaction block: plain connection, own timeout.
        async with self.pool.acquire() as conn:
            await conn.execute("SET lock_timeout = '3s'")
            await conn.execute(statement)
        return {"created": parsed["name"], "table": parsed["table"], "columns": parsed["columns"]}


class FakeInspector:
    """In-memory stand-in shaped like a small e-commerce schema."""

    def __init__(self, extra_indexes: dict[str, list[str]] | None = None,
                 slow: list[dict[str, Any]] | None = None):
        self._indexes: dict[str, list[str]] = {
            "orders": ["orders_pkey (id)"],
            "customers": ["customers_pkey (id)", "customers_email_key (email)"],
        }
        for table, idx in (extra_indexes or {}).items():
            self._indexes.setdefault(table, []).extend(idx)
        self._slow = slow if slow is not None else [
            {"query": "SELECT * FROM orders WHERE customer_id = $1 ORDER BY created_at DESC",
             "calls": 48210, "mean_ms": 182.4, "total_ms": 8793500.0, "rows": 9},
            {"query": "SELECT * FROM customers WHERE email = $1",
             "calls": 1203, "mean_ms": 0.08, "total_ms": 96.2, "rows": 1},
        ]
        self.created: list[str] = []

    async def slow_queries(self, limit: int) -> list[dict[str, Any]]:
        return self._slow[:limit]

    async def explain(self, sql: str) -> Any:
        validate_readonly_query(sql)
        m = re.search(r"FROM (\w+) WHERE (\w+) =", sql, re.IGNORECASE)
        if not m:
            return [{"Plan": {"Node Type": "Result"}}]
        table, col = m.group(1), m.group(2)
        if any(f"({col})" in i for i in self._indexes.get(table, [])):
            return [{"Plan": {"Node Type": "Index Scan", "Relation Name": table,
                              "Index Cond": f"({col} = $1)", "Total Cost": 8.44}}]
        return [{"Plan": {"Node Type": "Seq Scan", "Relation Name": table,
                          "Filter": f"({col} = $1)", "Total Cost": 41250.0,
                          "Plan Rows": 9}}]

    async def indexes(self, table: str) -> list[dict[str, Any]]:
        return [{"indexname": i.split(" ")[0], "indexdef": i} for i in self._indexes.get(table, [])]

    async def create_index(self, statement: str) -> dict[str, Any]:
        parsed = validate_create_index(statement)
        self._indexes.setdefault(parsed["table"], []).append(
            f"{parsed['name']} ({parsed['columns']})"
        )
        self.created.append(statement)
        return {"created": parsed["name"], "table": parsed["table"], "columns": parsed["columns"]}
