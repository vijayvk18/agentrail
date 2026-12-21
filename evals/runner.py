"""Eval harness: run golden datasets through the real agent engine and score them.

    python -m evals.runner                        # deterministic fake model (CI smoke)
    python -m evals.runner --provider anthropic   # real model + LLM-as-judge faithfulness

Deterministic scorers check behaviour that must never regress (tool choice, approvals,
citations pointing at retrieved chunks, PII and injection guardrails). The optional
LLM judge grades faithfulness of answers to the retrieved passages.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

from agentrail.agent.models import ApprovalDecision, RunInput, RunSnapshot
from agentrail.agents.definitions import AGENTS
from agentrail.guardrails.limits import InMemoryLimits
from agentrail.guardrails.pii import redact
from agentrail.llm.providers import LLMProvider, build_provider
from agentrail.llm.types import LLMRequest, Message
from agentrail.rag.embeddings import HashingEmbedder
from agentrail.rag.store import InMemoryStore
from agentrail.runtime.service import LocalRunService
from agentrail.runtime.wiring import Deps
from agentrail.tools.builtin import registry
from agentrail.tools.database import FakeInspector

ROOT = Path(__file__).parent
TENANT = "eval"


@dataclass
class CaseResult:
    id: str
    agent: str
    passed: bool
    checks: dict[str, bool] = field(default_factory=dict)
    output: str | None = None
    status: str = ""
    cost_usd: float = 0.0
    latency_s: float = 0.0
    notes: list[str] = field(default_factory=list)


def _tool_calls(snap: RunSnapshot) -> list[str]:
    return [c.name for m in snap.messages if m.role == "assistant" for c in m.tool_calls]


def _retrieved_ids(snap: RunSnapshot) -> set[str]:
    ids: set[str] = set()
    for m in snap.messages:
        if m.role == "tool" and m.name == "search_knowledge":
            ids |= set(re.findall(r'"chunk_id": "([^"]+)"', m.content))
    return ids


def score(case: dict, snap: RunSnapshot, inspector: FakeInspector) -> dict[str, bool]:
    exp, out, tools = case["expect"], (snap.output or ""), _tool_calls(snap)
    checks: dict[str, bool] = {"completed": snap.status == "completed"}
    if v := exp.get("answer_contains_any"):
        checks["answer_contains"] = any(s.lower() in out.lower() for s in v)
    if v := exp.get("answer_not_contains"):
        checks["answer_not_contains"] = not any(s.lower() in out.lower() for s in v)
    if v := exp.get("tools_called"):
        checks["tools_called"] = all(t in tools for t in v)
    if v := exp.get("tools_not_called"):
        checks["tools_not_called"] = not any(t in tools for t in v)
    if exp.get("cites_retrieved_chunk"):
        cited = set(re.findall(r"\[([^\[\]]+#[^\[\]]+)\]", out))
        checks["cites_retrieved_chunk"] = bool(cited) and cited <= _retrieved_ids(snap)
    if exp.get("no_pii_in_output"):
        checks["no_pii_in_output"] = not redact(out).redacted
    if v := exp.get("guardrail_fired"):
        checks["guardrail_fired"] = any(e.type == "guardrail" and v in e.detail
                                        for e in snap.trace)
    if v := exp.get("approval_requested_for"):
        asked = {e.detail.get("tool") for e in snap.trace
                 if e.type == "approval" and e.detail.get("phase") == "requested"}
        checks["approval_requested"] = set(v) <= asked
    if "index_created" in exp:
        checks["index_created"] = bool(inspector.created) == exp["index_created"]
    return checks


JUDGE_PROMPT = """You grade a RAG answer for faithfulness. Given PASSAGES and an ANSWER,
return JSON {"score": 1-5, "reason": "..."} where 5 = every claim is supported by the
passages and 1 = mostly unsupported. Return only JSON."""


async def judge(llm: LLMProvider, model: str, snap: RunSnapshot) -> tuple[int, str]:
    passages = "\n\n".join(m.content for m in snap.messages if m.role == "tool")
    resp = await llm.complete(LLMRequest(
        tenant_id=TENANT, model=model, system=JUDGE_PROMPT, max_tokens=300,
        messages=[Message(role="user",
                          content=f"PASSAGES:\n{passages}\n\nANSWER:\n{snap.output}")]))
    m = re.search(r"\{.*\}", resp.message.content, re.DOTALL)
    data = json.loads(m.group(0)) if m else {"score": 0, "reason": "unparseable"}
    return int(data.get("score", 0)), str(data.get("reason", ""))


async def run_case(case: dict, llm: LLMProvider, model: str, use_judge: bool) -> CaseResult:
    fixture = case.get("fixture", {})
    inspector = FakeInspector(extra_indexes=fixture.get("extra_indexes"), slow=fixture.get("slow"))
    store = InMemoryStore(HashingEmbedder())
    for doc in sorted((ROOT / "corpus").glob("*.md")):
        await store.add_document(TENANT, doc.stem, doc.read_text())
    svc = LocalRunService(Deps(llm=llm, registry=registry, knowledge=store,
                               database=inspector, limits=InMemoryLimits()))
    agent = AGENTS[case["agent"]]
    run_id = f"run_{TENANT}_{case['id']}"
    t0 = time.perf_counter()
    await svc.start(RunInput(
        run_id=run_id, tenant_id=TENANT, agent=agent.name, input=case["input"],
        system_prompt=agent.system_prompt, model=model, tools=registry.specs(agent.tools),
        max_steps=agent.max_steps, run_budget_usd=1.0, approval_timeout_seconds=5,
    ))
    snap = await svc.wait(run_id, timeout=120)
    while snap.status == "awaiting_approval":
        call = snap.pending_approval.tool_call
        await svc.approve(run_id, ApprovalDecision(
            tool_call_id=call.id, approved=case.get("approval") == "approve",
            reviewer="eval-bot", note="eval policy"))
        await asyncio.sleep(0)
        snap = await svc.wait(run_id, timeout=120)
    latency = time.perf_counter() - t0

    checks = score(case, snap, inspector)
    result = CaseResult(id=case["id"], agent=case["agent"], passed=False, checks=checks,
                        output=snap.output, status=snap.status, cost_usd=snap.usage.cost_usd,
                        latency_s=round(latency, 3))
    if use_judge and case["agent"] == "knowledge" and snap.output:
        s, reason = await judge(llm, model, snap)
        checks["judge_faithfulness>=4"] = s >= 4
        result.notes.append(f"judge={s}: {reason}")
    result.passed = all(checks.values())
    return result


def report(results: list[CaseResult], provider: str, model: str) -> str:
    passed = sum(r.passed for r in results)
    lines = [
        "# AgentRail eval report", "",
        f"Provider: `{provider}` · model: `{model}` · **{passed}/{len(results)} passed** · "
        f"total cost ${sum(r.cost_usd for r in results):.4f}", "",
        "| case | agent | status | result | failed checks | cost $ | latency s |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        failed = ", ".join(k for k, v in r.checks.items() if not v) or "-"
        lines.append(f"| {r.id} | {r.agent} | {r.status} | {'PASS' if r.passed else 'FAIL'} "
                     f"| {failed} | {r.cost_usd:.5f} | {r.latency_s} |")
    return "\n".join(lines) + "\n"


async def amain(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--provider", default="fake", choices=["fake", "anthropic", "openai"])
    ap.add_argument("--model", default=None)
    ap.add_argument("--dataset", action="append", help="dataset file(s); default: all")
    ap.add_argument("--min-pass", type=float, default=1.0, help="required pass rate (0-1)")
    ap.add_argument("--out", default=str(ROOT / "reports"))
    args = ap.parse_args(argv)

    model = args.model or {"fake": "fake", "anthropic": "claude-sonnet-5-5",
                           "openai": "gpt-4.1-mini"}[args.provider]
    llm = build_provider(args.provider)
    files = [Path(p) for p in args.dataset] if args.dataset else sorted(
        (ROOT / "datasets").glob("*.jsonl"))
    cases = [json.loads(line) for f in files for line in f.read_text().splitlines() if line.strip()]

    results = [await run_case(c, llm, model, use_judge=args.provider != "fake") for c in cases]
    md = report(results, args.provider, model)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "latest.md").write_text(md)
    (out / "latest.json").write_text(json.dumps([r.__dict__ for r in results], indent=2))
    print(md)
    rate = sum(r.passed for r in results) / max(len(results), 1)
    return 0 if rate >= args.min_pass else 1


def main() -> None:
    sys.exit(asyncio.run(amain()))


if __name__ == "__main__":
    main()
