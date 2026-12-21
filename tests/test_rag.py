from agentrail.rag.chunking import chunk_document
from agentrail.rag.embeddings import HashingEmbedder
from agentrail.rag.store import InMemoryStore, rrf

DOC = """# Handbook

## Leave
Employees receive 24 days of paid leave per year. Unused days carry over up to 8.

## On-call
SEV-1 pages must be acknowledged within 5 minutes. The rotation starts on Monday.
"""


def test_chunking_keeps_headings_and_ids_stable():
    a = chunk_document("t1", "hb", DOC)
    b = chunk_document("t1", "hb", DOC)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert {c.heading for c in a} == {"Leave", "On-call"}
    assert all(c.chunk_id.startswith("hb#") for c in a)


def test_chunking_splits_long_sections_with_overlap():
    long = "## Big\n\n" + " ".join(f"Sentence number {i} is here." for i in range(200))
    chunks = chunk_document("t", "d", long, max_tokens=60, overlap_tokens=15)
    assert len(chunks) > 5
    first_tail = chunks[0].text.split(". ")[-1]
    assert first_tail.rstrip(".") in chunks[1].text  # overlap carried forward


def test_rrf_rewards_agreement():
    scores = rrf([["a", "b", "c"], ["b", "a", "d"]])
    assert max(scores, key=scores.get) in {"a", "b"}
    assert scores["d"] < scores["a"]


async def test_hybrid_search_finds_answer():
    store = InMemoryStore(HashingEmbedder())
    await store.add_document("t1", "hb", DOC)
    hits = await store.search("t1", "how fast must a SEV-1 page be acknowledged", k=2)
    assert hits and "5 minutes" in hits[0].text


async def test_tenant_isolation():
    store = InMemoryStore(HashingEmbedder())
    await store.add_document("acme", "hb", DOC)
    assert await store.search("globex", "paid leave", k=3) == []


async def test_reingest_replaces_document():
    store = InMemoryStore(HashingEmbedder())
    await store.add_document("t", "hb", DOC)
    await store.add_document("t", "hb", "## Leave\nEmployees receive 30 days of leave.")
    hits = await store.search("t", "days of paid leave", k=5)
    assert all("24 days" not in h.text for h in hits)
