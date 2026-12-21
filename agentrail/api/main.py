"""HTTP API. Run with `uvicorn agentrail.api.main:app`."""

from __future__ import annotations

import hmac
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from agentrail.agent.models import ApprovalDecision, RunInput, RunSnapshot
from agentrail.agents.definitions import AGENTS
from agentrail.config import Settings, TenantConfig, get_settings
from agentrail.runtime.service import LocalRunService, RunNotFound, RunService, TemporalRunService
from agentrail.runtime.wiring import Deps, build_deps


class CreateRun(BaseModel):
    agent: str
    input: str = Field(min_length=1, max_length=8000)
    model: str | None = None


class RunCreated(BaseModel):
    run_id: str
    status_url: str


class Approval(BaseModel):
    tool_call_id: str
    approved: bool
    note: str | None = Field(default=None, max_length=2000)


class Document(BaseModel):
    doc_id: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    text: str = Field(min_length=1, max_length=500_000)


def create_app(settings: Settings | None = None, deps: Deps | None = None,
               service: RunService | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.deps = deps or await build_deps(settings)
        if service is not None:
            app.state.service = service
        elif settings.runtime == "temporal":
            from temporalio.client import Client
            from temporalio.contrib.pydantic import pydantic_data_converter

            client = await Client.connect(settings.temporal_address,
                                          namespace=settings.temporal_namespace,
                                          data_converter=pydantic_data_converter)
            app.state.service = TemporalRunService(client, settings.task_queue)
        else:
            app.state.service = LocalRunService(app.state.deps)
        yield

    app = FastAPI(title="AgentRail", version="0.1.0", lifespan=lifespan)
    tenants = settings.tenants()

    def tenant(x_api_key: str = Header(...)) -> TenantConfig:
        for key, cfg in tenants.items():
            if hmac.compare_digest(key, x_api_key):
                return cfg
        raise HTTPException(401, "invalid API key")

    def own_run(run_id: str, t: TenantConfig) -> None:
        # Run ids embed the tenant; refuse cross-tenant access before touching the backend.
        if not run_id.startswith(f"run_{t.tenant_id}_"):
            raise HTTPException(404, "run not found")

    @app.get("/healthz")
    async def healthz():
        return {"ok": True, "runtime": settings.runtime, "llm": settings.llm_provider}

    @app.get("/v1/agents")
    async def list_agents(t: TenantConfig = Depends(tenant)):
        return [{"name": a.name, "description": a.description, "tools": a.tools}
                for a in AGENTS.values() if a.name in t.allowed_agents]

    @app.post("/v1/runs", status_code=202, response_model=RunCreated)
    async def create_run(body: CreateRun, request: Request, t: TenantConfig = Depends(tenant)):
        d: Deps = request.app.state.deps
        agent = AGENTS.get(body.agent)
        if agent is None or agent.name not in t.allowed_agents:
            raise HTTPException(403, f"agent '{body.agent}' is not enabled for this tenant")
        if not await d.limits.allow_request(t.tenant_id, t.requests_per_minute):
            raise HTTPException(429, "rate limit exceeded")
        spent = await d.limits.month_spend(t.tenant_id)
        if spent >= t.monthly_budget_usd:
            raise HTTPException(402, f"monthly budget exhausted (${spent:.2f})")

        run_id = f"run_{t.tenant_id}_{uuid.uuid4().hex[:16]}"
        await request.app.state.service.start(RunInput(
            run_id=run_id,
            tenant_id=t.tenant_id,
            agent=agent.name,
            input=body.input,
            system_prompt=agent.system_prompt,
            model=body.model or settings.llm_model,
            tools=d.registry.specs(agent.tools),
            max_steps=agent.max_steps,
            max_tokens=agent.max_tokens,
            run_budget_usd=min(t.run_budget_usd, t.monthly_budget_usd - spent),
            approval_timeout_seconds=settings.approval_timeout_seconds,
        ))
        return RunCreated(run_id=run_id, status_url=f"/v1/runs/{run_id}")

    @app.get("/v1/runs/{run_id}", response_model=RunSnapshot)
    async def get_run(run_id: str, request: Request, t: TenantConfig = Depends(tenant)):
        own_run(run_id, t)
        try:
            return await request.app.state.service.get(run_id)
        except RunNotFound as e:
            raise HTTPException(404, "run not found") from e

    @app.post("/v1/runs/{run_id}/approvals", status_code=202)
    async def approve(run_id: str, body: Approval, request: Request,
                      t: TenantConfig = Depends(tenant),
                      x_reviewer: str | None = Header(default=None)):
        own_run(run_id, t)
        try:
            snap = await request.app.state.service.get(run_id)
        except RunNotFound as e:
            raise HTTPException(404, "run not found") from e
        pending = snap.pending_approval
        if pending is None or pending.tool_call.id != body.tool_call_id:
            raise HTTPException(409, "no pending approval with that tool_call_id")
        await request.app.state.service.approve(run_id, ApprovalDecision(
            tool_call_id=body.tool_call_id, approved=body.approved,
            reviewer=x_reviewer or t.tenant_id, note=body.note))
        return {"accepted": True}

    @app.post("/v1/documents", status_code=201)
    async def ingest(doc: Document, request: Request, t: TenantConfig = Depends(tenant)):
        n = await request.app.state.deps.knowledge.add_document(t.tenant_id, doc.doc_id, doc.text)
        return {"doc_id": doc.doc_id, "chunks": n}

    @app.get("/v1/usage")
    async def usage(request: Request, t: TenantConfig = Depends(tenant)):
        spent = await request.app.state.deps.limits.month_spend(t.tenant_id)
        return {"tenant_id": t.tenant_id, "month_spend_usd": round(spent, 6),
                "monthly_budget_usd": t.monthly_budget_usd}

    return app


app = create_app()
