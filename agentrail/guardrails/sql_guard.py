"""Allow-list validation for SQL the agent wants to run.

The model never gets a raw SQL connection. Read tools accept only a single
SELECT/WITH statement (and run it under EXPLAIN in a read-only transaction);
the one write tool accepts only `CREATE INDEX CONCURRENTLY` of a fixed shape.
Defence in depth: the DB role used by tools also lacks write grants.
"""

from __future__ import annotations

import re

_IDENT = r"[A-Za-z_][A-Za-z0-9_]{0,62}"
_QUALIFIED = rf"{_IDENT}(?:\.{_IDENT})?"
_FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|truncate|grant|revoke|create|copy|vacuum|"
    r"call|do|execute|prepare|listen|notify|set|reset|lock|pg_sleep|dblink|lo_import)\b",
    re.IGNORECASE,
)
_CREATE_INDEX = re.compile(
    rf"""^\s*CREATE\s+INDEX\s+CONCURRENTLY\s+
        (?:IF\s+NOT\s+EXISTS\s+)?
        (?P<name>{_IDENT})\s+ON\s+(?P<table>{_QUALIFIED})\s*
        (?:USING\s+(?P<method>btree|hash|gin|gist|brin)\s*)?
        \((?P<cols>\s*{_IDENT}(?:\s+(?:ASC|DESC))?(?:\s*,\s*{_IDENT}(?:\s+(?:ASC|DESC))?)*\s*)\)
        \s*;?\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


class UnsafeSQLError(ValueError):
    pass


def _strip_literals(sql: str) -> str:
    sql = re.sub(r"--[^\n]*", " ", sql)
    sql = re.sub(r"/\*.*?\*/", " ", sql, flags=re.DOTALL)
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def validate_readonly_query(sql: str) -> str:
    cleaned = _strip_literals(sql).strip().rstrip(";").strip()
    if not cleaned:
        raise UnsafeSQLError("empty query")
    if ";" in cleaned:
        raise UnsafeSQLError("multiple statements are not allowed")
    if not re.match(r"^(select|with)\b", cleaned, re.IGNORECASE):
        raise UnsafeSQLError("only SELECT / WITH queries can be explained")
    if m := _FORBIDDEN.search(cleaned):
        raise UnsafeSQLError(f"forbidden keyword: {m.group(0)}")
    return sql.strip().rstrip(";")


def validate_create_index(statement: str) -> dict[str, str]:
    m = _CREATE_INDEX.match(statement)
    if not m:
        raise UnsafeSQLError(
            "only `CREATE INDEX CONCURRENTLY [IF NOT EXISTS] name ON table [USING method] (cols)` "
            "is allowed (no expressions, partial predicates or multiple statements)"
        )
    return {
        "name": m.group("name"),
        "table": m.group("table"),
        "method": (m.group("method") or "btree").lower(),
        "columns": ",".join(c.strip() for c in m.group("cols").split(",")),
    }
