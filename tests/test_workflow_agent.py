"""离线验证 ToolNode 循环、消息关联、退出额度及命令行输出。"""

import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.graph import END, START

from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.llm import LLMClient, client
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow import __main__ as cli

_DEVICE = {"device_id": "SIM-002"}


def _call(name, ident, args=None):
    """构造一个可关联的模型工具请求。"""
    return {"name": name, "id": ident, "args": _DEVICE if args is None else args}


def _requests(*calls):
    """生成一轮包含指定调用的 AIMessage。"""
    return AIMessage(content="", tool_calls=list(calls))


def _fake(*responses):
    """按指定序列返回消息或异常。"""
    llm = Mock()
    llm.invoke.side_effect = responses
    return llm


def test_graph_has_tool_loop_and_exclusive_edges():
    graph = build_agent_workflow(Mock(), create_tool_registry())
    assert {(edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges} == {
        (START, "validate_input", False), ("validate_input", "call_model", False),
        ("call_model", "tools", True), ("call_model", "budget_exhausted", True), ("call_model", "finalize", True),
        ("tools", "call_model", True), ("tools", "budget_exhausted", True), ("tools", "finalize", True),
        ("budget_exhausted", "finalize", False), ("finalize", END, False),
    }
    assert graph.config["recursion_limit"] == 20


def test_direct_answer_keeps_initial_messages_and_registry():
    registry = create_tool_registry()
    answer = AIMessage(content="这是一个基础说明。")
    llm = _fake(answer)
    result = build_agent_workflow(llm, registry, max_rounds=1, max_tool_calls=0).invoke({"query": "  说明  "})
    assert result["status"] == "completed" and result["result"] == answer.content
    assert result["visited_nodes"] == ["validate_input", "call_model", "finalize"]
    first, user, last = result["messages"]
    assert isinstance(first, SystemMessage) and isinstance(user, HumanMessage)
    assert user.content == "说明" and last is answer
    assert result["model_call_count"] == 1 and result["tool_call_count"] == 0
    assert llm.invoke.call_args.kwargs == {"tools": registry.list_tools()}


def test_one_tool_message_round_trip():
    request = _requests(_call("read_voltage", "call-1"))
    final = AIMessage(content="模拟电压为 2.8 V。")
    llm = _fake(request, final)
    result = build_agent_workflow(llm, create_tool_registry(), max_rounds=2, max_tool_calls=1).invoke({"query": "读取"})
    _, _, ai, reply, answer = result["messages"]
    assert ai is request and answer is final
    assert isinstance(reply, ToolMessage) and reply.tool_call_id == "call-1" and reply.name == "read_voltage"
    assert reply.status == "success" and json.loads(reply.content)["simulated"] is True
    assert json.loads(reply.content)["voltage_v"] == 2.8
    assert llm.invoke.call_args.args[0][-2:] == [ai, reply]
    assert result["model_call_count"] == 2 and result["tool_call_count"] == 1 and result["status"] == "completed"
    assert result["visited_nodes"] == ["validate_input", "call_model", "tools", "call_model", "finalize"]


def test_multiple_rounds_mixed_batch_and_independent_runs():
    llm = _fake(
        _requests(_call("get_device_id", "name", {"device_name": "控制板 B"})),
        _requests(_call("read_temperature", "temp"), _call("read_fault_code", "fault")),
        AIMessage(content="第一轮任务完成。"), AIMessage(content="第二轮任务完成。"),
    )
    graph = build_agent_workflow(llm, create_tool_registry())
    first = graph.invoke({"query": "查模拟设备"})
    second = graph.invoke({"query": "问候"})
    assert first["visited_nodes"] == ["validate_input", "call_model", "tools", "call_model", "tools", "call_model", "finalize"]
    replies = [message for message in first["messages"] if isinstance(message, ToolMessage)]
    assert [reply.tool_call_id for reply in replies] == ["name", "temp", "fault"]
    assert [item.name for item in first["tool_trace"]] == ["get_device_id", "read_temperature", "read_fault_code"]
    assert first["model_call_count"] == 3 and first["tool_call_count"] == 3
    assert second["model_call_count"] == 1 and second["tool_call_count"] == 0
    assert second["tool_trace"] == [] and second["sources"] == []
    assert len(second["messages"]) == 3 and second["messages"][1].content == "问候"


@pytest.mark.parametrize(("call", "code"), [
    (_call("unregistered_test", "bad", {}), "unknown_tool"),
    (_call("read_voltage", "bad", {"device_id": "private-invalid-input"}), "invalid_arguments"),
])
def test_unknown_and_invalid_tool_requests_get_safe_paired_receipts(call, code):
    llm = _fake(_requests(call), AIMessage(content="无法获得读数。"))
    result = build_agent_workflow(llm, create_tool_registry()).invoke({"query": "读电压"})
    reply = llm.invoke.call_args.args[0][-1]
    assert reply.status == "error" and reply.tool_call_id == "bad"
    assert json.loads(reply.content)["code"] == code and "private-invalid-input" not in reply.content
    assert result["status"] == "insufficient" and result["exit_reason"] == "unresolved_tools"
    assert result["tool_call_count"] == 1 and result["model_call_count"] == 2


@pytest.mark.parametrize("fatal", [False, True])
def test_tool_failures_distinguish_recoverable_and_terminal(fatal):
    registry = create_tool_registry()
    original = registry.remove("read_voltage")
    calls = Mock()

    @tool
    def read_voltage(device_id: str) -> dict:
        """模拟临时超时或不可恢复的读取失败。"""
        calls()
        if calls.call_count == 1:
            failure = RuntimeError if fatal else TimeoutError
            raise failure("private tool stack")
        return original.invoke({"device_id": device_id})

    registry.register(read_voltage)
    llm = _fake(
        _requests(_call("read_voltage", "first")), _requests(_call("read_voltage", "retry")),
        AIMessage(content="模拟读数已恢复。"),
    )
    result = build_agent_workflow(llm, registry).invoke({"query": "读取"})
    reply = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert reply.tool_call_id == "first" and reply.status == "error" and "private tool stack" not in reply.content
    assert result["status"] == ("failed" if fatal else "completed")
    assert json.loads(reply.content)["code"] == ("tool_failed" if fatal else "tool_timeout")
    assert llm.invoke.call_count == (1 if fatal else 3)
    assert result["tool_call_count"] == (1 if fatal else 2)


@pytest.mark.parametrize(("response", "reason"), [
    (LLMError("private provider data", code="timeout"), "llm:timeout"),
    (AIMessage(content=" "), "empty_answer"),
    (_requests(_call("read_voltage", "dup"), _call("read_temperature", "dup")), "invalid_tool_association"),
    (AIMessage(content="", invalid_tool_calls=[
        {"name": "read_voltage", "args": "{", "id": "bad", "error": "invalid"},
    ]), "invalid_tool_association"),
    (AIMessage(content="截断", response_metadata={"finish_reason": "length"}), "incomplete_answer"),
])
def test_bad_model_response_never_enters_tool_node(response, reason):
    result = build_agent_workflow(_fake(response), create_tool_registry()).invoke({"query": "测试"})
    assert result["status"] == "failed" and result["exit_reason"] == reason
    assert result["visited_nodes"] == ["validate_input", "call_model", "finalize"]
    assert len(result["messages"]) == 2 and result["tool_call_count"] == 0
    assert "private provider data" not in result["result"]


@pytest.mark.parametrize(("rounds", "budget", "reason"), [(1, 16, "max_rounds"), (4, 0, "max_tool_calls"), (4, 1, "max_tool_calls")])
def test_budget_cancels_whole_batch_without_dispatch(rounds, budget, reason):
    registry = create_tool_registry()
    meter = Mock()

    @tool
    def budget_probe() -> str:
        """记录是否错误执行了取消的工具。"""
        meter()
        return "unexpected"

    registry.register(budget_probe)
    llm = _fake(_requests(_call("budget_probe", "one", {}), _call("budget_probe", "two", {})))
    result = build_agent_workflow(llm, registry, max_rounds=rounds, max_tool_calls=budget).invoke({"query": "测试"})
    assert result["status"] == "budget_exhausted" and result["exit_reason"] == reason
    assert result["visited_nodes"] == ["validate_input", "call_model", "budget_exhausted", "finalize"]
    assert result["tool_call_count"] == 0 and result["model_call_count"] == 1
    assert [(item.status, item.error_code) for item in result["tool_trace"]] == [("skipped", reason), ("skipped", reason)]
    assert [(message.tool_call_id, message.status) for message in result["messages"][-2:]] == [
        ("one", "error"), ("two", "error"),
    ]
    meter.assert_not_called()
    llm.invoke.assert_called_once()


def test_repeated_requests_stop_at_model_budget_with_all_pairs_closed():
    llm = Mock()
    llm.invoke.side_effect = lambda *args, **kwargs: _requests(
        _call("read_voltage", f"iteration-{llm.invoke.call_count}"),
    )
    result = build_agent_workflow(llm, create_tool_registry(), max_rounds=3).invoke({"query": "测试"})
    assert result["status"] == "budget_exhausted" and result["exit_reason"] == "max_rounds"
    assert result["model_call_count"] == 3 and result["tool_call_count"] == 2
    replies = [message for message in result["messages"] if isinstance(message, ToolMessage)]
    assert [reply.tool_call_id for reply in replies] == ["iteration-1", "iteration-2", "iteration-3"]
    assert [reply.status for reply in replies] == ["success", "success", "error"]
    assert result["visited_nodes"].count("finalize") == 1


def test_later_batch_exceeding_remaining_tool_budget_is_not_partially_run():
    llm = _fake(
        _requests(_call("read_voltage", "done")),
        _requests(_call("read_temperature", "skip-temp"), _call("read_fault_code", "skip-fault")),
    )
    result = build_agent_workflow(llm, create_tool_registry(), max_tool_calls=2).invoke({"query": "测试"})
    assert result["status"] == "budget_exhausted" and result["exit_reason"] == "max_tool_calls"
    assert result["tool_call_count"] == 1 and result["model_call_count"] == 2
    assert [item.status for item in result["tool_trace"]] == ["ok", "skipped", "skipped"]
    assert result["visited_nodes"].count("tools") == 1 and llm.invoke.call_count == 2


def test_replayed_tool_id_cannot_overwrite_earlier_pair():
    llm = _fake(_requests(_call("read_voltage", "same")), _requests(_call("read_temperature", "same")))
    result = build_agent_workflow(llm, create_tool_registry()).invoke({"query": "测试"})
    assert result["status"] == "failed" and result["exit_reason"] == "invalid_tool_association"
    assert result["messages"][-2].tool_calls[0]["name"] == "read_voltage"
    assert result["messages"][-1].tool_call_id == "same" and result["messages"][-1].status == "success"
    assert result["tool_call_count"] == 1


def test_actual_client_binds_the_same_registry(monkeypatch, settings):
    chat = Mock()
    chat.bind_tools.return_value.invoke.return_value = AIMessage(content="模拟说明。")
    monkeypatch.setattr(client, "create_chat_model", Mock(return_value=chat))
    registry = create_tool_registry()
    result = build_agent_workflow(LLMClient(settings), registry).invoke({"query": "描述"})
    assert result["status"] == "completed"
    chat.bind_tools.assert_called_once_with(registry.list_tools())


def test_agent_cli_preserves_validated_sources_and_hides_raw_tool_data(monkeypatch, capsys):
    registry = create_tool_registry()
    registry.remove("search_knowledge")
    row = RankedChunk(RetrievalResult(
        "chunk-1", "private tool data", 0.1, {"source": "simulated_startup.md", "page": 2},
    ), 1)
    retrieve = Mock(return_value=ControlledResults([row], [row], [row], 17, "disabled"))
    registry.register(create_knowledge_tool(retrieve))
    llm = _fake(_requests(_call("search_knowledge", "kb", {"query": "启动"})), AIMessage(content="模拟分析。"))
    monkeypatch.setattr(cli, "create_tool_registry", lambda: registry)
    monkeypatch.setattr(cli, "load_settings", Mock(return_value=object()))
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", Mock(return_value=llm))
    assert cli.main(["分析", "--agent"]) == 0
    text = capsys.readouterr().out
    output = json.loads(text)
    assert output["simulated"] is True and output["sources"][0]["simulated"] is True
    assert output["sources"][0]["chunk_id"] == "chunk-1"
    assert output["sources"][0]["metadata"] == {"source": "simulated_startup.md", "page": 2}
    assert output["tools"] == [{"round": 1, "name": "search_knowledge", "status": "ok", "error_code": None}]
    assert output["model_call_count"] == 2 and output["status"] == "completed"
    assert "private tool data" not in text
    retrieve.assert_called_once_with("启动", "hybrid", {})


def test_cli_reports_budget_status_and_rejects_mode_conflict(monkeypatch, capsys):
    llm = _fake(_requests(_call("read_voltage", "one")))
    monkeypatch.setattr(cli, "load_settings", Mock(return_value=object()))
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", Mock(return_value=llm))
    assert cli.main(["读取", "--agent", "--max-tool-calls", "0"]) == 1
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "budget_exhausted" and output["exit_reason"] == "max_tool_calls"
    assert output["tool_call_count"] == 0
    with pytest.raises(SystemExit) as error:
        cli.main(["读取", "--agent", "--real"])
    assert error.value.code == 2
