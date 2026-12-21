from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

DIM = 384


class Embedder(Protocol):
    dim: int

    async def embed(self, texts: list[str]) -> list[list[float]]: ...


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


class HashingEmbedder:
    """Deterministic, dependency-free embedding (feature hashing of unigrams + bigrams).

    Good enough for tests, CI and offline demos; swap for OpenAIEmbedder in real use.
    """

    dim = DIM

    async def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            vec = [0.0] * self.dim
            toks = tokenize(text)
            for feat in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:], strict=False)]:
                h = int(hashlib.md5(feat.encode()).hexdigest(), 16)
                vec[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class OpenAIEmbedder:
    def __init__(self, model: str = "text-embedding-3-small", dim: int = DIM):
        import openai

        self._client = openai.AsyncOpenAI()
        self.model, self.dim = model, dim

    async def embed(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.embeddings.create(model=self.model, input=texts,
                                                    dimensions=self.dim)
        return [d.embedding for d in resp.data]


def build_embedder(name: str) -> Embedder:
    return OpenAIEmbedder() if name == "openai" else HashingEmbedder()
