import pytest

from agentrail.agent.models import RunInput
from agentrail.agents.definitions import AGENTS
from agentrail.guardrails.limits import InMemoryLimits
from agentrail.llm.fake import PolicyFakeLLM
from agentrail.rag.embeddings import HashingEmbedder
from agentrail.rag.store import InMemoryStore
from agentrail.runtime.wiring import Deps
from agentrail.tools.builtin import registry
from agentrail.tools.database import FakeInspector


def make_input(agent: str = "index_advisor", run_id: str = "run_acme_test", **kw) -> RunInput:
    a = AGENTS[agent]
    base = dict(run_id=run_id, tenant_id="acme", agent=a.name, input="go",
                system_prompt=a.system_prompt, model="fake", tools=registry.specs(a.tools),
                max_steps=a.max_steps, run_budget_usd=1.0, approval_timeout_seconds=30)
    base.update(kw)
    return RunInput(**base)


@pytest.fixture
def deps() -> Deps:
    return Deps(llm=PolicyFakeLLM(), registry=registry, knowledge=InMemoryStore(HashingEmbedder()),
                database=FakeInspector(), limits=InMemoryLimits())
