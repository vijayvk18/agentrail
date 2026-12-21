"""Tenant-isolated hybrid retrieval: dense (cosine) + lexical (BM25 / ts_rank) fused
with Reciprocal Rank Fusion. RRF needs no score calibration between the two
retrievers, which is why it is the default here.

`PgVectorStore` relies on two isolation layers: every query filters by tenant_id
and Postgres row-level security (see db/init.sql) enforces it again using the
`app.tenant_id` setting scoped to the transaction.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Protocol

from pydantic import BaseModel

from agentrail.rag.chunking import Chunk, chunk_document
from agentrail.rag.embeddings import Embedder, tokenize

RRF_K = 60


class SearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    text: str
    heading: str | None = None
    score: float


class KnowledgeStore(Protocol):
    async def add_document(self, tenant_id: str, doc_id: str, text: str) -> int: ...
    async def search(self, tenant_id: str, query: str, k: int = 4) -> list[SearchHit]: ...


def rrf(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return scores


class InMemoryStore:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self._chunks: dict[str, list[tuple[Chunk, list[float], Counter[str]]]] = {}

    async def add_document(self, tenant_id: str, doc_id: str, text: str) -> int:
        chunks = chunk_document(tenant_id, doc_id, text)
        vecs = await self.embedder.embed([f"{c.heading or ''}\n{c.text}" for c in chunks])
        rows = self._chunks.setdefault(tenant_id, [])
        rows[:] = [r for r in rows if r[0].doc_id != doc_id]  # re-ingest replaces
        rows.extend(
            (c, v, Counter(tokenize(f"{c.heading or ''} {c.text}")))
            for c, v in zip(chunks, vecs, strict=True)
        )
        return len(chunks)

    def _bm25(self, rows, query: str, k1: float = 1.5, b: float = 0.75) -> list[str]:
        q = tokenize(query)
        n = len(rows)
        avgdl = sum(sum(tf.values()) for _, _, tf in rows) / max(n, 1)
        df = Counter(t for _, _, tf in rows for t in set(tf))
        scored = []
        for chunk, _, tf in rows:
            dl = sum(tf.values())
            s = 0.0
            for t in q:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5))
                s += idf * tf[t] * (k1 + 1) / (tf[t] + k1 * (1 - b + b * dl / avgdl))
            if s > 0:
                scored.append((s, chunk.chunk_id))
        return [cid for _, cid in sorted(scored, reverse=True)]

    async def search(self, tenant_id: str, query: str, k: int = 4) -> list[SearchHit]:
        rows = self._chunks.get(tenant_id, [])
        if not rows:
            return []
        (qv,) = await self.embedder.embed([query])
        dense = sorted(rows, key=lambda r: -sum(a * b for a, b in zip(qv, r[1], strict=True)))
        dense_ids = [r[0].chunk_id for r in dense[: k * 5]
                     if sum(a * b for a, b in zip(qv, r[1], strict=True)) > 0.05]
        lexical_ids = self._bm25(rows, query)[: k * 5]
        fused = rrf([dense_ids, lexical_ids])
        by_id = {r[0].chunk_id: r[0] for r in rows}
        top = sorted(fused.items(), key=lambda kv: -kv[1])[:k]
        return [
            SearchHit(chunk_id=cid, doc_id=by_id[cid].doc_id, text=by_id[cid].text,
                      heading=by_id[cid].heading, score=round(score, 5))
            for cid, score in top
        ]


_HYBRID_SQL = """
WITH vec AS (
    SELECT chunk_id, row_number() OVER (ORDER BY embedding <=> $1::vector) AS r
    FROM chunks WHERE tenant_id = $2
    ORDER BY embedding <=> $1::vector LIMIT $3
), kw AS (
    SELECT chunk_id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
    FROM chunks, websearch_to_tsquery('english', $4) AS q
    WHERE tenant_id = $2 AND tsv @@ q
    ORDER BY ts_rank_cd(tsv, q) DESC LIMIT $3
)
SELECT c.chunk_id, c.doc_id, c.text, c.heading,
       COALESCE(1.0 / ($6 + vec.r), 0) + COALESCE(1.0 / ($6 + kw.r), 0) AS score
FROM vec FULL OUTER JOIN kw USING (chunk_id)
JOIN chunks c ON c.tenant_id = $2 AND c.chunk_id = COALESCE(vec.chunk_id, kw.chunk_id)
ORDER BY score DESC
LIMIT $5
"""


class PgVectorStore:
    def __init__(self, pool, embedder: Embedder):
        self.pool, self.embedder = pool, embedder

    @staticmethod
    def _vec(v: list[float]) -> str:
        return "[" + ",".join(f"{x:.6f}" for x in v) + "]"

    async def add_document(self, tenant_id: str, doc_id: str, text: str) -> int:
        chunks = chunk_document(tenant_id, doc_id, text)
        vecs = await self.embedder.embed([f"{c.heading or ''}\n{c.text}" for c in chunks])
        async with self.pool.acquire() as conn, conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            await conn.execute("DELETE FROM chunks WHERE tenant_id=$1 AND doc_id=$2",
                               tenant_id, doc_id)
            await conn.executemany(
                "INSERT INTO chunks (chunk_id, tenant_id, doc_id, heading, text, position, "
                "embedding) VALUES ($1,$2,$3,$4,$5,$6,$7::vector)",
                [(c.chunk_id, tenant_id, doc_id, c.heading, c.text, c.position, self._vec(v))
                 for c, v in zip(chunks, vecs, strict=True)],
            )
        return len(chunks)

    async def search(self, tenant_id: str, query: str, k: int = 4) -> list[SearchHit]:
        (qv,) = await self.embedder.embed([query])
        async with self.pool.acquire() as conn, conn.transaction(readonly=True):
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            rows = await conn.fetch(_HYBRID_SQL, self._vec(qv), tenant_id, k * 5, query, k, RRF_K)
        return [SearchHit(chunk_id=r["chunk_id"], doc_id=r["doc_id"], text=r["text"],
                          heading=r["heading"], score=float(r["score"])) for r in rows]
