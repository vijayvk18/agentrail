"""Per-tenant rate limiting and spend tracking.

Redis-backed in production (atomic Lua token bucket + INCRBYFLOAT ledger keyed by
month), with an in-memory implementation for tests and the local runtime.
"""

from __future__ import annotations

import time
from datetime import UTC, datetime
from typing import Protocol

_TOKEN_BUCKET_LUA = """
local key = KEYS[1]
local rate = tonumber(ARGV[1])        -- tokens per second
local capacity = tonumber(ARGV[2])
local now = tonumber(ARGV[3])
local state = redis.call('HMGET', key, 'tokens', 'ts')
local tokens = tonumber(state[1]) or capacity
local ts = tonumber(state[2]) or now
tokens = math.min(capacity, tokens + (now - ts) * rate)
local allowed = 0
if tokens >= 1 then tokens = tokens - 1; allowed = 1 end
redis.call('HSET', key, 'tokens', tokens, 'ts', now)
redis.call('EXPIRE', key, math.ceil(capacity / rate) + 1)
return allowed
"""


def _month() -> str:
    return datetime.now(UTC).strftime("%Y-%m")


class Limits(Protocol):
    async def allow_request(self, tenant_id: str, per_minute: int) -> bool: ...
    async def add_spend(self, tenant_id: str, usd: float) -> float: ...
    async def month_spend(self, tenant_id: str) -> float: ...


class InMemoryLimits:
    def __init__(self) -> None:
        self._buckets: dict[str, tuple[float, float]] = {}
        self._spend: dict[str, float] = {}

    async def allow_request(self, tenant_id: str, per_minute: int) -> bool:
        rate, cap, now = per_minute / 60.0, float(per_minute), time.monotonic()
        tokens, ts = self._buckets.get(tenant_id, (cap, now))
        tokens = min(cap, tokens + (now - ts) * rate)
        allowed = tokens >= 1
        self._buckets[tenant_id] = (tokens - 1 if allowed else tokens, now)
        return allowed

    async def add_spend(self, tenant_id: str, usd: float) -> float:
        key = f"{tenant_id}:{_month()}"
        self._spend[key] = round(self._spend.get(key, 0.0) + usd, 6)
        return self._spend[key]

    async def month_spend(self, tenant_id: str) -> float:
        return self._spend.get(f"{tenant_id}:{_month()}", 0.0)


class RedisLimits:
    def __init__(self, url: str):
        import redis.asyncio as redis

        self._r = redis.from_url(url, decode_responses=True)
        self._bucket = self._r.register_script(_TOKEN_BUCKET_LUA)

    async def allow_request(self, tenant_id: str, per_minute: int) -> bool:
        allowed = await self._bucket(
            keys=[f"rl:{tenant_id}"], args=[per_minute / 60.0, per_minute, time.time()]
        )
        return bool(allowed)

    async def add_spend(self, tenant_id: str, usd: float) -> float:
        key = f"spend:{tenant_id}:{_month()}"
        total = await self._r.incrbyfloat(key, usd)
        await self._r.expire(key, 60 * 60 * 24 * 40)
        return float(total)

    async def month_spend(self, tenant_id: str) -> float:
        return float(await self._r.get(f"spend:{tenant_id}:{_month()}") or 0.0)
