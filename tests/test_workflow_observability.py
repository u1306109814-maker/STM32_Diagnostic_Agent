"""离线验证追踪关联、载荷边界、消息用量和原生流式接口。"""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import TypedDict
from unittest.mock import Mock
from uuid import UUID

import httpx
import pytest
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, StateGraph
from langgraph.pregel import _retry
from langsmith import get_tracing_context
from requests import Response, Session

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import ErrorKind, LLMError
from stm32_diagnostic_agent.execution import request_with_retry
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.observability import TokenUsage

PRIVATE = "do-not-export-fixture-5579"
TASK = {"query": f"模拟设备测试 {PRIVATE}"}


def _reply(text="模拟诊断完成", *, message_id=None, tokens=None):
    usage = None if tokens is None else dict(input_tokens=tokens, output_tokens=tokens, total_tokens=2 * tokens)
    return AIMessage(content=text, id=message_id, usage_metadata=usage)


def _tool_reply():
    return AIMessage(content="", tool_calls=[
        {"name": "read_temperature", "args": {"device_id": "SIM-987"}, "id": PRIVATE},
    ], usage_metadata={"input_tokens": 3, "output_tokens": 1, "total_tokens": 4})


def _setup(*replies, answers=None, clock=None, **overrides):
    model, called = Mock(), []
    model.invoke.side_effect = answers if answers is not None else list(replies)

    @tool
    def read_temperature(device_id: str) -> str:
        """返回模拟设备温度。"""
        called.append(device_id)
        return json.dumps({
            "status": "ok", "temperature_c": 36, "unit": "°C", "simulated": True,
            "device_id": device_id, "device_name": PRIVATE, "device_state": "normal",
        })

    registry = ToolRegistry()
    registry.register(read_temperature)
    settings = ExecutionSettings(retry_base_delay=0, retry_max_delay=0, **overrides.pop("settings", {}))
    if clock is not None:
        overrides["clock"] = clock
    return build_agent_workflow(model, registry, execution_settings=settings, **overrides), model, called


def _rows(state):
    return [json.loads(line) for line in Path(state["trace_file"]).read_text(encoding="utf-8").splitlines()]


def test_local_trace_spans_and_time(tmp_path):
    now = [5.0]
    replies = iter([_tool_reply(), _reply(tokens=4)])

    def answer(*_args, **_kwargs):
        now[0] += 0.125
        return next(replies)

    graph, model, tools = _setup(answers=answer, clock=lambda: now[0])
    state = graph.invoke(TASK, trace_local=True, trace_directory=tmp_path)
    rows = _rows(state)
    starts = {row["span_id"]: row for row in rows if row["event"] == "start"}
    ends = {row["span_id"]: row for row in rows if row["event"] == "end"}
    root = rows[0]
    assert root["trace_id"] == root["span_id"] == state["trace_id"] and root["parent_id"] is None
    assert UUID(root["trace_id"]).version == 4
    assert starts.keys() == ends.keys()
    assert {row["trace_id"] for row in rows} == {root["trace_id"]}
    assert {row["name"] for row in starts.values() if row["kind"] == "node"} == {
        "validate_input", "call_model", "tools", "finalize",
    }
    tool_span, = [row for row in starts.values() if row["kind"] == "tool"]
    assert starts[tool_span["parent_id"]]["name"] == "tools"
    assert tool_span["metadata"]["tool_name"] == "read_temperature"
    assert tool_span["metadata"]["tool_call_id"] != PRIVATE
    model_spans = [row for row in starts.values() if row["kind"] == "model"]
    assert len(model_spans) == model.invoke.call_count == 2
    for span in model_spans:
        assert starts[span["parent_id"]]["name"] == "call_model"
        assert ends[span["span_id"]]["metadata"]["duration_seconds"] == 0.125
    assert ends[root["span_id"]]["metadata"]["duration_seconds"] == 0.25
    assert ends[root["span_id"]]["metadata"]["exit_reason"] == "completed"
    assert len(tools) == 1 and PRIVATE not in json.dumps(rows)
    assert isinstance(state["messages"][-2], ToolMessage) and state["messages"][-2].tool_call_id == PRIVATE
    assert state["token_usage"]["total_tokens"] == 12
    assert state["token_usage"]["input_tokens"] == 7 and state["token_usage"]["output_tokens"] == 5


def test_separate_runs_have_separate_traces_and_usage(tmp_path):
    graph, _, _ = _setup(_reply(message_id="same", tokens=1), _reply(message_id="same", tokens=2))
    first = graph.invoke(TASK, trace_local=True, trace_directory=tmp_path)
    second = graph.invoke(TASK, trace_local=True, trace_directory=tmp_path)
    assert first["trace_id"] != second["trace_id"] and first["trace_file"] != second["trace_file"]
    assert _rows(first)[0]["trace_id"] != _rows(second)[0]["trace_id"]
    assert first["token_usage"]["total_tokens"] == 2 and second["token_usage"]["total_tokens"] == 4


def test_usage_duplicate_missing_and_known_zero():
    usage = TokenUsage()
    usage.record(_reply(message_id="same", tokens=0))
    usage.record(_reply(message_id="same", tokens=5))
    usage.record(_reply())
    assert usage.summary(2) == {
        "input_tokens": None, "output_tokens": None, "total_tokens": None,
        "known_totals": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
        "known_attempts": 1, "unknown_attempts": 1,
    }
    assert usage.summary(1)["total_tokens"] == 0
    assert TokenUsage().summary(1)["known_totals"] is None


def test_usage_deduplicates_anonymous_reply_after_graph_assigns_id():
    usage = TokenUsage()
    reply = _reply(tokens=2)
    usage.record(reply)
    reply.id = "assigned-by-graph"
    usage.record(reply)
    assert usage.summary(2)["known_totals"]["total_tokens"] == 4
    assert usage.summary(2)["unknown_attempts"] == 1


def test_retry_and_error_handler_are_recorded_without_state_commit(tmp_path, monkeypatch):
    monkeypatch.setattr(_retry, "time", SimpleNamespace(time=lambda: 0, sleep=lambda _seconds: None))
    failure = LLMError(PRIVATE, code="timeout", kind=ErrorKind.TIMEOUT, retryable=True)
    graph, model, _ = _setup(failure, failure, max_attempts=2)
    progress = []
    state = graph.invoke(TASK, trace_local=True, trace_directory=tmp_path, progress=progress.append)
    rows = _rows(state)
    assert model.invoke.call_count == 2 and state["retry_count"] == 1
    assert state["exit_reason"] == "retry_exhausted" and state["status"] == "failed"
    assert state["token_usage"]["unknown_attempts"] == 2
    assert [row["metadata"]["attempt"] for row in rows if row["event"] == "retry"] == [2]
    assert [row["metadata"]["error_kind"] for row in rows
            if row["kind"] == "model" and row["event"] == "end"] == ["timeout", "timeout"]
    assert any(row["name"] == "error_handler" and row["event"] == "end" for row in rows)
    assert any(row["event"] == "retry" for row in progress)
    assert PRIVATE not in json.dumps(rows + progress)


@pytest.mark.parametrize(("timeout", "expected"), [(False, "budget_exhausted"), (True, "timed_out")])
def test_streamed_budget_and_timeout_exit_are_traced(timeout, expected, tmp_path):
    now = [0.0]

    def answer(*_args, **_kwargs):
        now[0] += 2 if timeout else 0
        return _tool_reply()

    graph, model, tools = _setup(answers=answer, clock=lambda: now[0], max_tool_calls=0,
                                 settings={"task_timeout": 1})
    progress = []
    state = graph.invoke(TASK, trace_local=True, trace_directory=tmp_path, progress=progress.append)
    assert state["status"] == expected and model.invoke.call_count == 1 and not tools
    assert any(row["name"] == ("error_handler" if timeout else "budget_exhausted") for row in progress)
    assert _rows(state)[-1]["metadata"]["exit_reason"] == ("task_timeout" if timeout else "max_tool_calls")
    if not timeout:
        assert state["messages"][-1].tool_call_id == PRIVATE


def test_default_disables_ambient_langsmith(monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", PRIVATE)
    transport = Mock(side_effect=AssertionError("不应调用 LangSmith 传输"))
    monkeypatch.setattr(Session, "send", transport)

    def answer(*_args, **_kwargs):
        assert get_tracing_context()["enabled"] is False
        return _reply()

    graph, model, _ = _setup(answers=answer)
    state = graph.invoke(TASK)
    assert model.invoke.call_count == 1 and state["trace_langsmith_status"] == "disabled"
    transport.assert_not_called()


@pytest.mark.parametrize(("http_status", "delivery"), [(202, "sent"), (302, "failed"), (403, "failed")])
def test_langsmith_prepared_request_is_whitelisted(monkeypatch, http_status, delivery):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", f"lsv2_{PRIVATE}")
    monkeypatch.setenv("LANGSMITH_ENDPOINT", "https://untrusted.invalid")
    monkeypatch.setenv("STM32_LANGSMITH_PROJECT", "offline-demo")
    monkeypatch.setenv("STM32_LANGSMITH_RUN_NAME", "mock-run")
    monkeypatch.setenv("STM32_LANGSMITH_TAGS", "demo,offline")
    sent = []

    def send(_session, request, **kwargs):
        sent.append((request, kwargs))
        response = Response()
        response.status_code = http_status
        response.request = request
        response.url = request.url
        response._content = b"{}"
        return response

    monkeypatch.setattr(Session, "send", send)
    graph, _, tools = _setup(_tool_reply(), AIMessage(content=PRIVATE, additional_kwargs={"reasoning": PRIVATE}))
    def progress(event):
        if "metadata" in event:
            event["metadata"]["tampering"] = PRIVATE

    state = graph.invoke(TASK, trace_langsmith=True, progress=progress)
    assert state["status"] == "completed" and state["trace_langsmith_status"] == delivery
    assert len(tools) == 1
    (request, kwargs), = sent
    assert request.url == "https://api.smith.langchain.com/runs/batch"
    assert kwargs["allow_redirects"] is False and kwargs["timeout"] == (1.5, 1.5)
    assert request.headers["x-api-key"] == f"lsv2_{PRIVATE}"
    for value in (PRIVATE, "SIM-987", "temperature_c", "reasoning", '"device_id"'):
        assert value.encode() not in request.body
    batch = json.loads(request.body)
    root, *children = batch["post"]
    assert root["name"] == "mock-run" and root["id"] == state["trace_id"]
    assert root["parent_run_id"] is None and len(children) >= 6
    destinations = {row["id"] for row in batch["post"]}
    for row in batch["post"]:
        assert row["tags"] == ["demo", "offline"] and row["session_name"] == "offline-demo"
        assert row["trace_id"] == root["id"] and row["inputs"] == {} and "error" not in row
        if row is not root:
            assert row["parent_run_id"] in destinations


def test_local_trace_failure_does_not_change_business_status(tmp_path):
    destination = tmp_path / "file"
    destination.write_text("fixture", encoding="utf-8")
    graph, _, _ = _setup(_reply())
    state = graph.invoke(TASK, trace_local=True, trace_directory=destination)
    assert state["status"] == "completed"
    assert state["trace_local_status"] == "failed" and state["trace_file"] is None


def test_stream_and_invoke_have_same_result_with_no_duplicate_calls(tmp_path):
    graph, model, tools = _setup(_tool_reply(), _reply("同一结果", tokens=2),
                                 _tool_reply(), _reply("同一结果", tokens=2))
    ordinary = graph.invoke(TASK)
    assert model.invoke.call_count == 2 and len(tools) == 1
    progress = []
    streamed = graph.invoke(TASK, progress=progress.append, trace_local=True, trace_directory=tmp_path)
    assert model.invoke.call_count == 4 and len(tools) == 2
    for key in ("result", "status", "exit_reason", "visited_nodes", "tool_trace", "sources", "token_usage"):
        assert ordinary[key] == streamed[key]
    assert [row["name"] for row in progress if row["event"] == "node_update"] == streamed["visited_nodes"]
    assert any(row["kind"] == "tool" for row in progress if "kind" in row)
    assert PRIVATE not in json.dumps(progress)


def test_underlying_retry_event_inside_tool_span(tmp_path):
    registry = ToolRegistry()
    attempts = []

    @tool
    def read_temperature(device_id: str) -> str:
        """模拟一个使用共享请求重试的只读工具。"""
        def request(_timeout):
            attempts.append(1)
            if len(attempts) == 1:
                raise httpx.ReadTimeout(PRIVATE)
            return '{"status": "ok", "simulated": true}'

        return request_with_retry("embedding", 1, request)

    registry.register(read_temperature)
    model = Mock()
    model.invoke.side_effect = [_tool_reply(), _reply()]
    graph = build_agent_workflow(model, registry, execution_settings=ExecutionSettings(
        retry_base_delay=0, retry_max_delay=0,
    ))
    progress = []
    state = graph.invoke(TASK, progress=progress.append, trace_local=True, trace_directory=tmp_path)
    event, = [row for row in progress if row["event"] == "retry"]
    assert event["kind"] == "tool" and event["metadata"]["service"] == "embedding"
    assert event["metadata"]["error_kind"] == "timeout"
    assert state["request_attempt_count"] == len(attempts) == 2 and state["retry_count"] == 1


def test_native_values_and_messages_modes_in_minimal_offline_graph():
    class Demo(TypedDict):
        result: str

    model = FakeListChatModel(responses=["OK"])
    graph = StateGraph(Demo)
    graph.add_node("generate", lambda _state: {"result": model.invoke([HumanMessage(content="模拟")]).text})
    graph.add_edge(START, "generate")
    graph.add_edge("generate", END)
    rows = list(graph.compile().stream({"result": ""}, stream_mode=["values", "messages"]))
    assert [value["result"] for kind, value in rows if kind == "values"] == ["", "OK"]
    chunks = [value[0] for kind, value in rows if kind == "messages"]
    assert all(isinstance(chunk, AIMessageChunk) for chunk in chunks) and "".join(chunk.text for chunk in chunks) == "OK"


def test_cli_streams_on_stderr_and_leaves_final_json_on_stdout(monkeypatch, tmp_path, capsys):
    monkeypatch.chdir(tmp_path)
    graph, _, _ = _setup(_tool_reply(), _reply())
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "LLMClient", lambda _settings: None)
    monkeypatch.setattr(cli, "build_agent_workflow", lambda *_args, **_kwargs: graph)
    monkeypatch.delenv("LANGSMITH_API_KEY", raising=False)
    assert cli.main(["模拟查询", "--agent", "--stream", "--trace-local", "--trace-langsmith"]) == 0
    console = capsys.readouterr()
    final = json.loads(console.out)
    events = [json.loads(line) for line in console.err.splitlines()]
    assert final["status"] == "completed" and final["trace_langsmith_status"] == "missing_key"
    assert final["trace_file"].endswith(f'{final["trace_id"]}.jsonl')
    assert all(event["trace_id"] == final["trace_id"] for event in events)
    assert PRIVATE not in console.err and PRIVATE not in console.out


def test_cli_defaults_remain_uninstrumented(capsys):
    assert cli.main(["模拟查询"]) == 0
    console = capsys.readouterr()
    assert "trace_id" not in json.loads(console.out) and not console.err
    with pytest.raises(SystemExit) as error:
        cli.main(["模拟查询", "--stream"])
    assert error.value.code == 2
