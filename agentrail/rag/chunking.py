"""Structure-aware chunking: split on headings/paragraphs first, then pack to a size
budget with overlap, keeping the nearest heading as context for each chunk."""

from __future__ import annotations

import hashlib
import re

from pydantic import BaseModel


class Chunk(BaseModel):
    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    heading: str | None = None
    position: int = 0


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def chunk_document(
    tenant_id: str,
    doc_id: str,
    text: str,
    max_tokens: int = 220,
    overlap_tokens: int = 40,
) -> list[Chunk]:
    blocks: list[tuple[str | None, str]] = []
    heading: str | None = None
    for para in re.split(r"\n\s*\n", text.strip()):
        para = para.strip()
        if not para:
            continue
        if m := re.match(r"^#{1,6}\s+(.*)", para):
            heading = m.group(1).strip()
            rest = para[m.end():].strip()
            if rest:
                blocks.append((heading, rest))
            continue
        blocks.append((heading, para))

    chunks: list[Chunk] = []
    buf: list[str] = []
    buf_heading: str | None = None

    def flush() -> None:
        if not buf:
            return
        body = " ".join(buf).strip()
        digest = hashlib.sha1(f"{tenant_id}:{doc_id}:{len(chunks)}:{body}".encode()).hexdigest()
        chunks.append(Chunk(chunk_id=f"{doc_id}#{len(chunks)}-{digest[:6]}", doc_id=doc_id,
                            tenant_id=tenant_id, text=body, heading=buf_heading,
                            position=len(chunks)))

    for block_heading, para in blocks:
        if block_heading != buf_heading and buf:
            flush()
            buf = []
        buf_heading = block_heading
        for sentence in re.split(r"(?<=[.!?])\s+", para):
            if buf and _approx_tokens(" ".join(buf + [sentence])) > max_tokens:
                flush()
                # carry a tail of the previous chunk for continuity
                tail: list[str] = []
                for s in reversed(buf):
                    if _approx_tokens(" ".join([s, *tail])) > overlap_tokens:
                        break
                    tail.insert(0, s)
                buf = tail
            buf.append(sentence)
    flush()
    return chunks
