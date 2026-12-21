"""Temporal worker entrypoint: `python -m agentrail.workflows.worker`."""

from __future__ import annotations

import asyncio
import logging

from temporalio.client import Client
from temporalio.contrib.pydantic import pydantic_data_converter
from temporalio.worker import Worker

from agentrail.config import get_settings
from agentrail.runtime.wiring import build_deps
from agentrail.workflows.activities import AgentActivities
from agentrail.workflows.agent_workflow import AgentWorkflow


def build_worker(client: Client, task_queue: str, deps) -> Worker:
    acts = AgentActivities(deps.llm, deps.registry, deps.knowledge, deps.database, deps.limits)
    return Worker(
        client,
        task_queue=task_queue,
        workflows=[AgentWorkflow],
        activities=[acts.llm_complete, acts.execute_tool],
    )


async def run() -> None:
    logging.basicConfig(level=logging.INFO)
    settings = get_settings()
    client = await Client.connect(settings.temporal_address, namespace=settings.temporal_namespace,
                                  data_converter=pydantic_data_converter)
    deps = await build_deps(settings)
    worker = build_worker(client, settings.task_queue, deps)
    logging.info("worker listening on task queue %s", settings.task_queue)
    await worker.run()


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
