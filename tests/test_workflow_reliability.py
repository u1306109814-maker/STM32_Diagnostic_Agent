"""离线验证原生重试、软时间预算、模型与工具错误和异步节点超时。"""

import asyncio
import json
import socket
from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.errors import NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.pregel import _retry
from langgraph.types import TimeoutPolicy

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import ErrorKind, LLMError
from stm32_diagnostic_agent.execution import request_with_retry
from stm32_diagnostic_agent.llm import LLMClient, client as llm_module
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow import __main__ as cli

_SOCKET_CONNECT = socket.socket.connect


@pytest.fixture
def timeline(monkeypatch):
    """可控时钟和 LangGraph 退避睡眠，测试不等待墙钟。"""
    now = [0.0]
    sleeps = []

    def sleep(seconds):
        sleeps.append(seconds)
        now[0] += seconds

    fake_time = SimpleNamespace(time=lambda: now[0], monotonic=lambda: now[0], sleep=sleep)
    monkeypatch.setattr(_retry, "time", fake_time)
    return fake_time, now, sleeps


def _llm(*replies):
    """依次返回指定模型消息或抛出指定异常。"""
    model = Mock()
    model.invoke.side_effect = replies
    return model


def _transient(code="connection", *, kind=ErrorKind.NETWORK, retry_after=0):
    """模拟已由供应商边界确认的临时异常。"""
    return LLMError("private-provider-response", code=code, kind=kind, retryable=True,
                    retry_after_seconds=retry_after, original_type="OfflineProviderFailure")


def _calls(*names):
    """构造单批带不同 ID 的测试工具请求。"""
    return AIMessage(content="", tool_calls=[
        {"name": name, "args": {}, "id": f"tool-{index}"} for index, name in enumerate(names)
    ])


def _run(model, timeline, **overrides):
    """运行一次图，使用注入的单调时钟。"""
    return build_agent_workflow(
        model, create_tool_registry(), clock=timeline[0].monotonic,
        execution_settings=ExecutionSettings(**overrides),
    ).invoke({"query": "离线验证"})


def test_retry_succeeds_without_duplicate_messages_or_trace(timeline, caplog):
    final = AIMessage(content="离线成功。", id="final")
    model = _llm(_transient(), _transient(), final)
    with caplog.at_level("INFO"):
        state = _run(model, timeline, retry_base_delay=0.5, retry_max_delay=0.75)
    assert state["status"] == "completed" and state["model_call_count"] == 1
    assert state["model_node_attempt_count"] == state["model_invoke_attempt_count"] == 3
    assert state["model_request_attempt_count"] == 0
    assert timeline[2] == [0.5, 0.75] and state["elapsed_seconds"] == 1.25
    assert state["visited_nodes"] == ["validate_input", "call_model", "finalize"]
    assert state["messages"][-1] is final and len(state["messages"]) == 3
    assert "private-provider-response" not in caplog.text


@pytest.mark.parametrize(("code", "kind"), [("timeout", ErrorKind.TIMEOUT), ("rate_limit", ErrorKind.RATE_LIMIT)])
def test_native_error_handler_preserves_retry_exhaustion_and_original_error(timeline, code, kind):
    model = _llm(_transient(code, kind=kind), _transient(code, kind=kind), _transient(code, kind=kind))
    state = _run(model, timeline)
    assert state["status"] == "failed" and state["exit_reason"] == "retry_exhausted"
    assert state["error_kind"] == kind.value and state["error_code"] == code
    assert state["error_type"] == "OfflineProviderFailure"
    assert state["model_call_count"] == 1 and state["model_node_attempt_count"] == model.invoke.call_count == 3
    assert state["visited_nodes"] == ["validate_input", "call_model", "finalize"] and len(state["messages"]) == 2


@pytest.mark.parametrize("kind", [ErrorKind.AUTHENTICATION, ErrorKind.PERMISSION, ErrorKind.INVALID_ARGUMENTS])
def test_permanent_failure_never_retries(timeline, kind):
    model = _llm(LLMError("private-response", code=kind.value, kind=kind))
    state = _run(model, timeline)
    assert state["status"] == "failed" and state["error_kind"] == kind.value
    assert state["model_node_attempt_count"] == model.invoke.call_count == 1 and timeline[2] == []


def test_provider_retry_after_longer_than_graph_wait_stops_retry(timeline):
    model = _llm(_transient("rate_limit", kind=ErrorKind.RATE_LIMIT, retry_after=5))
    state = _run(model, timeline, retry_base_delay=0.5)
    assert state["exit_reason"] == "llm:rate_limit" and model.invoke.call_count == 1
    assert timeline[2] == []


def test_sdk_and_graph_retries_do_not_multiply(timeline, settings, monkeypatch):
    """真实 SDK 使用 MockTransport，LangGraph 的三次尝试只发送三条 HTTP。"""
    timeouts = []

    def respond(request):
        timeouts.append(request.extensions["timeout"]["read"])
        return httpx.Response(503, json={"error": {"message": "private-body"}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as transport:
        monkeypatch.setattr(llm_module, "ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=transport))
        model = LLMClient(settings.model_copy(update={"timeout": 30}))
        state = _run(model, timeline, task_timeout=6)
    assert state["exit_reason"] == "retry_exhausted" and state["http_status"] == 503
    assert timeouts == [6, 5.5, 4.5]
    assert state["model_node_attempt_count"] == state["model_request_attempt_count"] == state["request_attempt_count"] == 3
    assert state["model_call_count"] == 1


def test_retry_wait_respects_remaining_task_time(timeline):
    model = _llm(_transient(), _transient())
    state = _run(model, timeline, task_timeout=1.1, retry_base_delay=0.5)
    assert timeline[2] == [0.5]
    assert state["status"] == "timed_out" and state["exit_reason"] == "task_timeout"
    assert state["model_invoke_attempt_count"] == model.invoke.call_count == 2


def test_backoff_oversleep_checks_deadline_before_new_request(timeline, monkeypatch):
    fake_time, now, sleeps = timeline
    original = fake_time.sleep

    def oversleep(seconds):
        original(seconds)
        now[0] += 10

    monkeypatch.setattr(fake_time, "sleep", oversleep)
    model = _llm(_transient())
    state = _run(model, timeline, task_timeout=1)
    assert sleeps == [0.5] and state["status"] == "timed_out"
    assert state["model_node_attempt_count"] == 2 and state["model_invoke_attempt_count"] == model.invoke.call_count == 1


def test_task_deadline_closes_pending_batch_without_starting_later_tool(timeline):
    ran = Mock()

    @tool
    def slow_read() -> str:
        """模拟同步只读工具迟到完成。"""
        timeline[1][0] += 2
        return "late-result"

    @tool
    def later_read() -> str:
        """检查后续工具是否被错误启动。"""
        ran()
        return "unexpected"

    registry = create_tool_registry()
    registry.register(slow_read)
    registry.register(later_read)
    model = _llm(_calls("slow_read", "later_read"))
    graph = build_agent_workflow(
        model, registry, execution_settings=ExecutionSettings(task_timeout=1), clock=timeline[0].monotonic,
    )
    state = graph.invoke({"query": "测试任务超时"})
    assert state["status"] == "timed_out" and state["exit_reason"] == "task_timeout"
    assert state["tool_call_count"] == 1
    assert [item.status for item in state["tool_trace"]] == ["error", "skipped"]
    replies = [msg for msg in state["messages"] if isinstance(msg, ToolMessage)]
    assert [msg.tool_call_id for msg in replies] == ["tool-0", "tool-1"]
    assert all(msg.status == "error" and json.loads(msg.content)["code"] == "task_timeout" for msg in replies)
    assert "late-result" not in repr(state["messages"])
    ran.assert_not_called()
    model.invoke.assert_called_once()


def test_tool_timeout_is_recoverable_and_successful_sibling_is_not_replayed(timeline):
    ran = Mock()

    @tool
    def successful_read() -> str:
        """模拟一个先成功的工具。"""
        ran()
        return "success"

    @tool
    def slow_read() -> str:
        """模拟超过单工具软时限的同步调用。"""
        timeline[1][0] += 2
        return "late"

    registry = create_tool_registry()
    registry.register(successful_read)
    registry.register(slow_read)
    model = _llm(_calls("successful_read", "slow_read"), _transient(), AIMessage(content="参考资料不足。"))
    graph = build_agent_workflow(
        model, registry, execution_settings=ExecutionSettings(tool_timeout=1), clock=timeline[0].monotonic,
    )
    state = graph.invoke({"query": "测试工具超时"})
    assert state["status"] == "insufficient" and state["tool_call_count"] == 2
    assert state["model_call_count"] == 2 and state["model_node_attempt_count"] == 3
    assert state["visited_nodes"].count("tools") == 1 and state["visited_nodes"].count("call_model") == 2
    first, second = [msg for msg in state["messages"] if isinstance(msg, ToolMessage)]
    assert (first.tool_call_id, first.status, first.content) == ("tool-0", "success", "success")
    assert second.tool_call_id == "tool-1" and second.status == "error"
    assert json.loads(second.content)["code"] == "tool_timeout"
    ran.assert_called_once()


def test_tool_inner_http_retries_under_its_own_deadline(timeline):
    calls = []

    @tool
    def lookup() -> str:
        """模拟工具内部沿用阶段一请求重试。"""
        def http_request(timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise httpx.ConnectTimeout("test timeout")
            return "查找成功"
        return request_with_retry("embedding", 30, http_request)

    registry = create_tool_registry()
    registry.register(lookup)
    model = _llm(_calls("lookup"), AIMessage(content="查找完成。"))
    graph = build_agent_workflow(
        model, registry, clock=timeline[0].monotonic, max_attempts=1,
        execution_settings=ExecutionSettings(tool_timeout=2, retry_base_delay=0, retry_max_delay=0),
    )
    state = graph.invoke({"query": "第三方工具重试"})
    assert calls == [2, 2] and state["tool_call_count"] == 1
    assert state["request_attempt_count"] == 2 and state["model_node_attempt_count"] == 2


def test_native_async_timeout_policy_cancels_async_work(monkeypatch):
    """只在独立异步图上验证原生节点超时和取消。"""
    cancelled = []

    async def block(state):
        try:
            await asyncio.Future()
        finally:
            cancelled.append(True)

    def loop_factory():
        # Windows 的事件循环初始化内部唤醒管道时使用本地回环。
        blocked_connect = socket.socket.connect

        def connect(sock, address):
            if isinstance(address, tuple) and address[0] in ("127.0.0.1", "::1"):
                return _SOCKET_CONNECT(sock, address)
            return blocked_connect(sock, address)

        with monkeypatch.context() as bootstrap:
            bootstrap.setattr(socket.socket, "connect", connect)
            return asyncio.new_event_loop()

    graph = StateGraph(dict)
    graph.add_node("block", block, timeout=TimeoutPolicy(run_timeout=0.01))
    graph.add_edge(START, "block")
    graph.add_edge("block", END)
    with pytest.raises(NodeTimeoutError) as raised:
        asyncio.run(graph.compile().ainvoke({"query": "offline"}), loop_factory=loop_factory)
    assert raised.value.node == "block" and raised.value.kind == "run" and cancelled == [True]


def test_recursion_guard_returns_safe_terminal_result():
    model = _llm(AIMessage(content="不应成为最终结果。"))
    graph = build_agent_workflow(model, create_tool_registry())
    state = graph.invoke({"query": "低递归限额测试"}, {"recursion_limit": 1})
    assert state["status"] == "failed" and state["exit_reason"] == "graph_recursion_limit"
    assert state["error_type"] == "GraphRecursionError" and state["messages"] == []


def test_unexpected_node_error_remains_a_failure(timeline):
    state = _run(_llm(RuntimeError("private-error")), timeline)
    assert state["status"] == "failed" and state["exit_reason"] == "internal_error"
    assert state["error_type"] == "RuntimeError" and "private-error" not in repr(state)


def test_cli_keeps_exit_code_on_task_timeout(monkeypatch, capsys, timeline):
    model = _llm(_transient())
    monkeypatch.setattr(cli, "load_settings", Mock(return_value=object()))
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", Mock(return_value=model))
    builder = cli.build_agent_workflow
    monkeypatch.setattr(cli, "build_agent_workflow", lambda *a, **kw: builder(*a, **kw, clock=timeline[0].monotonic))
    assert cli.main(["测试", "--agent", "--task-timeout", "0.1", "--max-attempts", "3"]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "timed_out" and output["exit_reason"] == "task_timeout"
    assert output["model_call_count"] == output["model_invoke_attempt_count"] == 1
