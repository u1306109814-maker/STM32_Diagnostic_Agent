"""Actual graph/service context isolation and authorization regression."""
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore

from stm32_diagnostic_agent.service import AgentService, AgentServiceError, ExecutionContext
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import build_agent_workflow


def test_memory_reference_isolated_between_users_and_threads():
    seen = []

    class Model:
        def invoke(self, messages, **kwargs):
            seen.append(" ".join(message.text for message in messages))
            return AIMessage(content="done")

    graph = build_agent_workflow(Model(), ToolRegistry(), checkpointer=InMemorySaver(), store=InMemoryStore())
    service = AgentService(graph, owner_of={"thread-a": "a", "thread-b": "b"}.get,
                           memory_authorizer=lambda _: True)
    a = ExecutionContext("a", "task-a", "thread-a", "trace-a", "SIM-001")
    b = ExecutionContext("b", "task-b", "thread-b", "trace-b", "SIM-002")
    service.memory(context=a).set_report_language("private-preference-A")
    service.memory(context=b).set_report_language("private-preference-B")
    service.invoke({"query": "diagnose"}, context=a)
    service.invoke({"query": "diagnose"}, context=b)
    assert "private-preference-A" in seen[0] and "private-preference-B" not in seen[0]
    assert "private-preference-B" in seen[1] and "private-preference-A" not in seen[1]


def test_revoked_memory_authorization_is_checked_before_approval_resume():
    enabled = True
    calls = []

    @tool
    def read_voltage(device_id: str) -> str:
        """Return a simulated reading."""
        calls.append(device_id)
        return "3.3 V"

    class Model:
        def invoke(self, messages, **kwargs):
            return AIMessage(content="", tool_calls=[
                {"name": "read_voltage", "args": {"device_id": "SIM-002"}, "id": "reading"},
            ])

    registry = ToolRegistry()
    registry.register(read_voltage)
    graph = build_agent_workflow(Model(), registry, checkpointer=InMemorySaver(), store=InMemoryStore(),
                                 approval_tools=frozenset({"read_voltage"}))
    service = AgentService(graph, owner_of=lambda _: "owner", memory_authorizer=lambda _: enabled)
    context = ExecutionContext("owner", "task", "thread", "trace", "SIM-002")
    pending = service.invoke({"query": "measure"}, context=context)
    assert pending.status == "pending_approval"
    enabled = False
    with pytest.raises(AgentServiceError, match="execution_failed"):
        service.resume(pending.approval_id, "approve", context=context)
    assert calls == []
    assert service.resume(pending.approval_id, "reject", context=context).status == "rejected"
    assert calls == []


def test_cached_memory_is_reauthorized_before_second_model_call():
    enabled = True
    seen = []

    @tool
    def read_voltage(device_id: str) -> str:
        """Return a simulated reading."""
        return "3.3 V"

    class Model:
        def invoke(self, messages, **kwargs):
            nonlocal enabled
            seen.append(" ".join(message.text for message in messages))
            enabled = False
            return AIMessage(content="", tool_calls=[
                {"name": "read_voltage", "args": {"device_id": "SIM-002"}, "id": "one"},
            ])

    registry = ToolRegistry()
    registry.register(read_voltage)
    graph = build_agent_workflow(Model(), registry, checkpointer=InMemorySaver(), store=InMemoryStore())
    service = AgentService(graph, owner_of=lambda _: "owner", memory_authorizer=lambda _: enabled)
    context = ExecutionContext("owner", "task", "thread", "trace", "SIM-002")
    service.memory(context=context).set_report_language("private-preference")
    result = service.invoke({"query": "measure"}, context=context)
    assert result.status == "failed"
    assert len(seen) == 1 and "private-preference" in seen[0]
