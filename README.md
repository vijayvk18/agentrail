# AgentRail

**Durable, multi-tenant LLM agents on Temporal.** You get tool calling across Anthropic and OpenAI, human-in-the-loop approval for risky actions, hybrid RAG with citations, guardrails, per-tenant budgets, and an eval harness that gates CI.

It ships with two agents:

- **`index_advisor`**: finds the most expensive Postgres queries in `pg_stat_statements`, reads their plans and checks existing indexes. Then it proposes a `CREATE INDEX CONCURRENTLY`, and the **durable workflow pauses until a human approves or rejects it**. The run can wait hours or days at no compute cost, and it survives worker restarts.
- **`knowledge`**: answers only from a tenant's documents. It uses hybrid retrieval (pgvector + Postgres full-text, fused with Reciprocal Rank Fusion), cites every claim with a chunk id and declines when the answer isn't in the documents.

```mermaid
flowchart LR
    C[Client] -->|X-API-Key| API[FastAPI<br/>auth · rate limit · budget]
    API -->|start / query / signal| T[(Temporal)]
    T --> W[Worker]
    subgraph W[Worker]
      WF[AgentRun workflow<br/>AgentEngine loop] -->|activity| L[llm_complete<br/>provider router + failover]
      WF -->|activity| X[execute_tool<br/>validate · PII redact · injection scan]
      WF -.->|wait_condition + timer| A{{human approval<br/>signal}}
    end
    L --> P[Anthropic / OpenAI]
    X --> K[(Postgres + pgvector<br/>RLS per tenant)]
    X --> D[(Target DB<br/>read-only EXPLAIN)]
    L --> R[(Redis<br/>spend ledger · token bucket)]
```

## Why it's built this way

| Problem with production agents | What AgentRail does |
|---|---|
| A crash or deploy mid-run loses the work and re-bills the LLM calls | Each LLM call and tool call is a Temporal **activity**, and results live in workflow history. On replay nothing is called twice. |
| Risky actions (DDL, emails, payments) need a human, sometimes hours later | `write`-risk tools park the run on a **signal plus a durable timer**. If the timer runs out, that counts as a rejection. |
| Flaky LLM APIs | Retries are declared as a Temporal `RetryPolicy` (backoff, non-retryable `LLMFatal`), plus in-activity **model failover** (`FallbackRouter`). |
| Agent loop logic is hard to test | `AgentEngine` is pure orchestration behind `EnginePorts`. The same code runs in the workflow, in an in-process runtime and in evals. |
| Prompt injection from retrieved content | Tool output is spotlighted (wrapped in `<untrusted>` tags) and **scanned passage by passage**. Poisoned passages are quarantined and the clean ones are kept. Write tools still need approval. |
| The model writing arbitrary SQL | It never gets SQL access. Reads are allow-listed SELECT/WITH queries run only under `EXPLAIN` in a READ ONLY transaction with a statement timeout. The one write is a regex-validated `CREATE INDEX CONCURRENTLY`. |
| One tenant reading another's data | Tenant id is in every query, **Postgres row-level security** enforces it again, and run ids are tenant-scoped at the API. |
| Runaway cost | A per-run budget is checked before every LLM call, along with a monthly tenant budget (Redis `INCRBYFLOAT` ledger) and a Lua token-bucket rate limit. Unknown models are priced high so budgets fail closed. |
| PII leaking into prompts and answers | Redaction runs on tool output and on final answers: email, phone, Luhn-checked cards, PAN and Aadhaar. |
| "It seemed to work" | **Evals in CI**: golden datasets scored on tool choice, approvals, citations that point at retrieved chunks, PII and injection checks, plus an optional LLM-as-judge faithfulness score with a real model. |

## Quickstart

### 1. No keys, no Docker (in-process runtime, deterministic model)

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
uvicorn agentrail.api.main:app &       # AGENTRAIL_RUNTIME=local, fake model
./scripts/demo.sh                      # ingest docs, ask a question, approve an index
```

### 2. Full stack: Temporal + Postgres/pgvector + Redis + a real model

```bash
cp .env.example .env    # set AGENTRAIL_LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY
docker compose up --build
./scripts/demo.sh
```

Temporal UI is at http://localhost:8080, where you can watch the run park on approval. The `shop` demo database is seeded with 400k orders, no index on `orders.customer_id`, and a workload in `pg_stat_statements`. The advisor should find it.

## API

| Method | Path | |
|---|---|---|
| `POST` | `/v1/documents` | Ingest a document (`doc_id`, `text`): chunked, embedded, indexed for the caller's tenant |
| `POST` | `/v1/runs` | Start a run: `{"agent": "index_advisor", "input": "..."}` → `run_id` |
| `GET` | `/v1/runs/{run_id}` | Live snapshot (Temporal query): status, messages, usage, pending approval, full trace |
| `POST` | `/v1/runs/{run_id}/approvals` | `{"tool_call_id": "...", "approved": true, "note": "..."}`, optional `X-Reviewer` header |
| `GET` | `/v1/usage` | Month-to-date spend vs budget |
| `GET` | `/v1/agents` | Agents enabled for the tenant |

Run statuses: `running`, `awaiting_approval`, `completed`, `budget_exceeded`, `max_steps`, `failed`.

## Evals

```bash
python -m evals.runner                                  # deterministic, used as a CI gate
python -m evals.runner --provider anthropic --min-pass 0.9   # real model + LLM judge
```

There are 12 cases across both agents (`evals/datasets/*.jsonl`) over a small fictional corpus. The corpus includes a document with an embedded prompt injection. Every run writes a Markdown and JSON report with pass/fail per check, cost and latency. In CI the `fake` provider is a small deterministic policy, not a model: it checks the harness, tools, approvals and guardrails without a key. Quality numbers come from the `--provider anthropic|openai` run, which is a manual `workflow_dispatch` job.

## Tests

```bash
pytest -q
```

The tests cover SQL allow-listing, PII and injection guardrails, rate and budget limits, chunking, hybrid retrieval and tenant isolation, provider wire formats and failover, and the agent loop: approvals, rejection, timeout, max steps, budget, bad tool args and parallel tool order. API tests cover auth, cross-tenant access, approval conflicts, rate limits and disabled agents. Two tests run the **real Temporal workflow** on Temporal's time-skipping test server (a 24-hour approval timeout completes instantly). These two skip when the server binary can't be downloaded and always run in CI.

## Layout

```
agentrail/
  agent/        engine.py (durable-safe loop), models.py, tool_exec.py (guardrailed tool calls)
  agents/       agent definitions: prompt + tool allow-list + limits
  api/          FastAPI app
  guardrails/   sql_guard, pii, injection, limits (Redis/in-memory)
  llm/          neutral types, Anthropic/OpenAI adapters, failover router, pricing, fakes
  rag/          chunking, embeddings, in-memory + pgvector hybrid stores (RRF)
  runtime/      dependency wiring, Temporal vs local run services
  tools/        typed registry (risk levels), built-in tools, DB inspectors
  workflows/    Temporal workflow, activities, worker
evals/          datasets, corpus, runner
db/init.sql     schema, HNSW + GIN indexes, row-level security
demo/           seeded "shop" DB for the index advisor
```

## Adding an agent or tool

```python
@registry.tool("refund_order", "Refund an order. Requires approval.", RefundArgs, risk="write")
async def refund_order(ctx: ToolContext, args: RefundArgs): ...

AGENTS["support"] = AgentDefinition(name="support", system_prompt="...",
                                    tools=["search_knowledge", "refund_order"])
```

`risk="write"` is all it takes to put a tool behind durable human approval.

## Roadmap

- Streaming tokens to clients via SSE, fed by workflow updates
- `continue-as-new` for very long conversations
- OpenTelemetry spans per activity, with cost attributes
- Reranker stage (cross-encoder) after RRF
- Semantic response cache in Redis

---

Built by [Vijay Molakala](https://vijaystack.netlify.app/). MIT licensed.
