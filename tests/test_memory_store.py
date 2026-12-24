"""Opt-in long-term memory lifecycle and integration checks."""
import os
import multiprocessing as mp
from dataclasses import replace

import pytest

from stm32_diagnostic_agent.memory import MemoryAccess, MemoryService
from stm32_diagnostic_agent.service import AgentService, AgentServiceError, ExecutionContext
from tests.test_long_tasks import DSN, postgres
from tests.test_task_rate_limit import allow_redis

pytestmark = pytest.mark.skipif(not DSN, reason="isolated PostgreSQL required")


def _read_memory_in_process(dsn, output):
    from stm32_diagnostic_agent.tasks.memory_store import open_memory_store

    context = ExecutionContext("owner", "next-task", "next-thread", "trace", "SIM-002")
    with open_memory_store(dsn) as store:
        service = MemoryService(store, MemoryAccess(context, lambda _: True))
        output.put(service.get_report_language()["content"])


def test_memory_shared_across_processes(postgres):
    from stm32_diagnostic_agent.tasks.memory_store import initialize_memory_store, open_memory_store

    _, dsn = postgres
    initialize_memory_store(dsn)
    context = ExecutionContext("owner", "task", "thread", "trace", "SIM-002")
    with open_memory_store(dsn) as store:
        MemoryService(store, MemoryAccess(context, lambda _: True)).set_report_language("English")
    ctx = mp.get_context("spawn")
    output = ctx.Queue()
    process = ctx.Process(target=_read_memory_in_process, args=(dsn, output))
    process.start()
    try:
        assert output.get(timeout=20) == "English"
        process.join(10)
        assert process.exitcode == 0
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        process.close()
        output.close()
        output.join_thread()


def test_shared_memory_records(postgres):
    from stm32_diagnostic_agent.tasks.memory_store import initialize_memory_store, open_memory_store

    _, dsn = postgres
    initialize_memory_store(dsn)
    initialize_memory_store(dsn)
    context = ExecutionContext("owner", "task", "thread", "trace", "SIM-002")
    with open_memory_store(dsn) as first, open_memory_store(dsn) as second:
        assert first.conn is not second.conn
        writer = MemoryService(first, MemoryAccess(context, lambda _: True))
        reader = MemoryService(second, MemoryAccess(replace(context, thread_id="next"), lambda _: True))
        writer.set_report_language("Chinese")
        writer.set_report_language("English")
        assert reader.get_report_language()["content"] == "English"
        one = writer.save_confirmed_experience("first", "verified")
        two = writer.save_confirmed_experience("second", "human_confirmed")
        assert one["memory_id"] != two["memory_id"]
        assert len(reader.verified_experiences()) == 2
        with pytest.raises(ValueError):
            writer.save_confirmed_experience("unverified", "pending")
        for changed in (replace(context, user_id="another"), replace(context, device_id="SIM-001")):
            assert MemoryService(second, MemoryAccess(changed, lambda _: True)).verified_experiences() == []
        writer.update_experience(one["memory_id"], "updated", "verified", status="inactive")
        assert reader.verified_experiences() == [two]
        writer.delete_memory(two["memory_id"])
        assert reader.verified_experiences() == []
    assert first.conn.closed and second.conn.closed


def test_service_memory_authorization_and_checkpoint_independence(postgres):
    from langgraph.checkpoint.memory import InMemorySaver
    from stm32_diagnostic_agent.tasks.memory_store import initialize_memory_store, open_memory_store
    from stm32_diagnostic_agent.tools.catalog import create_tool_registry
    from stm32_diagnostic_agent.workflow import build_agent_workflow
    from tests.test_long_tasks import Model

    _, dsn = postgres
    initialize_memory_store(dsn)
    context = ExecutionContext("owner", "task", "thread", "trace", "SIM-002")
    enabled = True
    with open_memory_store(dsn) as store:
        saver = InMemorySaver()
        workflow = build_agent_workflow(Model(), create_tool_registry(), checkpointer=saver, store=store)
        service = AgentService(workflow, owner_of=lambda _: "owner",
                               memory_authorizer=lambda _: enabled)
        memory = service.memory(context=context)
        memory.set_report_language("English")
        assert list(saver.list(None)) == []
        with pytest.raises(AgentServiceError, match="session_access_denied"):
            service.memory(context=replace(context, user_id="another"))
        enabled = False
        with pytest.raises(PermissionError):
            memory.get_report_language()
        with pytest.raises(PermissionError):
            memory.set_report_language("Chinese")
        with pytest.raises(PermissionError):
            memory.delete_memory("report_language")
        enabled = True
        assert memory.get_report_language()["content"] == "English"


@pytest.mark.skipif(not os.getenv("STM32_TASK_TEST_REDIS"), reason="Redis required")
def test_worker_memory_lifecycle_and_model_reference(postgres, allow_redis):
    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage
    from stm32_diagnostic_agent.tasks.api import create_app
    from stm32_diagnostic_agent.tasks.auth import build_jwt_dependency
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.memory_store import initialize_memory_store
    from stm32_diagnostic_agent.tools.catalog import create_tool_registry
    from stm32_diagnostic_agent.workflow import build_agent_workflow
    from tests.test_long_tasks import wait_for
    from tests.test_task_security import SETTINGS

    _, dsn = postgres
    seen = []

    class Model:
        def invoke(self, messages, **kwargs):
            seen.extend(str(message.content) for message in messages)
            return AIMessage(content="done")

    def factory(saver, *, store):
        graph = build_agent_workflow(Model(), create_tool_registry(), checkpointer=saver, store=store)
        assert graph.graph.store is store
        return graph

    def app():
        return create_app(dsn, build_jwt_dependency(SETTINGS), factory,
                          redis_url=os.environ["STM32_TASK_TEST_REDIS"], memory_enabled=True)

    with pytest.raises(RuntimeError, match="memory_store_not_initialized"):
        with TestClient(app()):
            pass
    initialize_memory_store(dsn)
    repo = Repository(dsn, secure_mode=True)
    try:
        repo.upsert_user("owner", "viewer")
        repo.set_device_permission("owner", "SIM-002", can_read=True)
        first, second = app(), app()
        with TestClient(first), TestClient(second):
            store = first.state.memory_store
            other = second.state.memory_store
            assert store.conn is not other.conn
            context = ExecutionContext("owner", "seed", "seed-thread", "trace", "SIM-002")
            MemoryService(store, MemoryAccess(context, lambda _: True)).set_report_language("memory-reference-737")
            task = repo.submit("owner", "new-thread", "one", "diagnose", device_id="SIM-002")
            result = wait_for(lambda: repo.get("owner", task["id"]), {"SUCCEEDED", "FAILED", "NEEDS_REVIEW"})
            assert result["status"] == "SUCCEEDED", result["error"]
            assert any("memory-reference-737" in message for message in seen)
        assert store.conn.closed and other.conn.closed
    finally:
        repo.engine.dispose()
