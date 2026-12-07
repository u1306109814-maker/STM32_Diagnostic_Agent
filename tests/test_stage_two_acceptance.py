"""覆盖阶段二跨编排兼容性及验收审查发现的边界。"""

import json
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langsmith.utils import get_env_var, tracing_is_enabled

from stm32_diagnostic_agent.agent import AgentLoop
from stm32_diagnostic_agent.agent.report_evidence import collect_report_evidence
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.schemas import DiagnosisAnalysis
from stm32_diagnostic_agent.tools import check
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.checkpoint import open_checkpointer


def _model(*calls):
    """构造只发送一次工具批次的确定性模型。"""
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(content="", tool_calls=[{"name": name, "id": call_id, "args": args}
                                        for name, call_id, args in calls]),
        AIMessage(content="已核对模拟读数，参考资料见 [S1]。"),
    ]
    return model


@pytest.fixture
def ambient_tracing(monkeypatch):
    """模拟进程开启追踪，退出时一并恢复环境及 LangSmith 的进程缓存。"""
    try:
        with monkeypatch.context() as environment:
            environment.setenv("LANGSMITH_TRACING", "true")
            environment.setenv("LANGCHAIN_TRACING_V2", "true")
            get_env_var.cache_clear()
            yield
    finally:
        get_env_var.cache_clear()


@pytest.mark.parametrize("max_tool_calls", [2, 1])
def test_native_and_graph_share_tools_message_protocol_and_budget(max_tool_calls):
    """用同一注册表和确定性模型比较设备结果、来源及整批额度。"""
    chunk = RankedChunk(RetrievalResult(
        "offline-chunk", "模拟启动资料", 0.7,
        {"source": "simulated_startup.md", "simulated": True}, "rrf",
    ), 1)
    retrieve = Mock(return_value=ControlledResults([chunk], [chunk], [chunk], 6, "disabled"))
    registry = create_tool_registry()
    registry.remove("search_knowledge")
    registry.register(create_knowledge_tool(retrieve))
    calls = [("read_voltage", "device-1", {"device_id": "SIM-002"}),
             ("search_knowledge", "ref-1", {"query": "启动无输出"})]
    native_model, graph_model = _model(*calls), _model(*calls)

    native = AgentLoop(native_model, registry, max_tool_calls=max_tool_calls).run("检查模拟设备")
    graph = build_agent_workflow(graph_model, registry, max_tool_calls=max_tool_calls).invoke({"query": "检查模拟设备"})
    native_replies = [message for message in native.messages if isinstance(message, ToolMessage)]
    graph_replies = [message for message in graph["messages"] if isinstance(message, ToolMessage)]
    for replies in (native_replies, graph_replies):
        assert [message.tool_call_id for message in replies] == ["device-1", "ref-1"]
    if max_tool_calls == 2:
        assert native.status == graph["status"] == "completed" and native.tool_calls == graph["tool_call_count"] == 2
        assert retrieve.call_count == 2
        for replies in (native_replies, graph_replies):
            data = json.loads(replies[0].content)
            assert data["simulated"] and data["voltage_v"] == 2.8
        native_source, = collect_report_evidence(native.messages).sources.values()
        graph_source, = graph["sources"]
        assert native_source == graph_source and graph_source.chunk_id == "offline-chunk"
        assert native_model.invoke.call_count == graph_model.invoke.call_count == 2
    else:
        assert native.status == "limit_reached" and graph["status"] == "budget_exhausted"
        assert native.tool_calls == graph["tool_call_count"] == 0
        assert all(reply.status == "error" for reply in [*native_replies, *graph_replies])
        assert native_model.invoke.call_count == graph_model.invoke.call_count == 1
        retrieve.assert_not_called()


def test_streaming_agent_with_one_worker_preserves_tool_results(monkeypatch):
    """真正执行单线程流式工具环，并在重现阻塞配置前使测试快速失败。"""
    model = _model(("read_voltage", "only-call", {"device_id": "SIM-002"}))
    workflow = build_agent_workflow(model, create_tool_registry())
    original = type(workflow.graph).stream

    def checked(graph, *args, **kwargs):
        """单线程图的 stream 模式不能占用原生 custom 等待器。"""
        config = kwargs.get("config") or (args[1] if len(args) > 1 else None) or {}
        if config.get("max_concurrency") == 1:
            assert "custom" not in (kwargs.get("stream_mode") or ())
        return original(graph, *args, **kwargs)

    monkeypatch.setattr(type(workflow.graph), "stream", checked)
    events = []
    result = workflow.invoke({"query": "检查模拟电压"}, {"max_concurrency": 1}, progress=events.append)
    assert result["status"] == "completed" and model.invoke.call_count == 2 and result["tool_call_count"] == 1
    assert any(row.get("kind") == "tool" and row["event"] == "end" for row in events)
    assert any(row["event"] == "node_update" and row["name"] == "tools" for row in events)


def test_nonfinite_tool_argument_rejected_before_approval():
    """非法 JSON 数值不能进入审批指纹、工具执行或消息历史。"""
    model = _model(("read_voltage", "bad-number", {"device_id": float("nan")}))
    config = {"configurable": {"thread_id": "invalid-json"}}
    with open_checkpointer("memory") as saver:
        workflow = build_agent_workflow(model, create_tool_registry(), checkpointer=saver,
                                        approval_tools=frozenset({"read_voltage"}))
        result = workflow.invoke({"query": "检查模拟电压"}, config)
        snapshot = workflow.get_state(config)
    assert result["status"] == "failed" and result["exit_reason"] == "invalid_tool_association"
    assert result["tool_call_count"] == 0 and model.invoke.call_count == 1
    assert not snapshot.interrupts and not snapshot.next
    assert all(not isinstance(message, AIMessage) for message in result["messages"])


@pytest.mark.parametrize("structured", [False, True])
def test_independent_llm_never_inherits_ambient_cloud_tracing(structured, settings, monkeypatch, ambient_tracing):
    """在独立 LLM 的真实封装内检查普通与结构化路径的 SDK 追踪开关。"""
    sdk = Mock()
    observed = []
    payload = json.dumps({"risk_level": "unknown", "possible_causes": [], "troubleshooting": [],
                          "summary": "离线模拟", "data_insufficient": True, "reference_ids": []})

    def invoke(*_args, **_kwargs):
        """只记录开关状态，不实例化或访问真实网络 SDK。"""
        observed.append(tracing_is_enabled())
        reply = AIMessage(content=payload)
        return {"raw": reply, "parsed": None, "parsing_error": None} if structured else reply

    sdk.invoke.side_effect = invoke
    sdk.with_structured_output.return_value.invoke.side_effect = invoke
    monkeypatch.setattr("stm32_diagnostic_agent.llm.client.create_chat_model", lambda _: sdk)
    llm = LLMClient(settings)
    messages = [HumanMessage(content="离线模拟")]
    assert tracing_is_enabled() is True
    if structured:
        assert llm.invoke_structured(messages, DiagnosisAnalysis).summary == "离线模拟"
    else:
        assert llm.invoke(messages).content == payload
    assert observed == [False] and tracing_is_enabled() is True


@pytest.mark.parametrize("direct_cli", [False, True])
def test_native_and_direct_tool_calls_ignore_ambient_cloud_tracing(direct_cli, monkeypatch, capsys, ambient_tracing):
    """原生 Agent 及显式的本地工具调用共用安全的执行边界。"""
    seen = []

    def diagnose_device(device_id: str) -> dict:
        """记录工具运行期间的 SDK 追踪开关。"""
        seen.append(tracing_is_enabled())
        return {"status": "ok", "simulated": True, "device_id": device_id}

    registry = ToolRegistry()
    registry.register(StructuredTool.from_function(diagnose_device))
    if direct_cli:
        monkeypatch.setattr(check, "create_tool_registry", lambda: registry)
        assert check.main(["call", "diagnose_device", "--args", '{"device_id":"SIM-002"}']) == 0
        assert json.loads(capsys.readouterr().out)["simulated"]
    else:
        model = _model(("diagnose_device", "check", {"device_id": "SIM-002"}))
        result = AgentLoop(model, registry).run("检查模拟设备")
        assert result.status == "completed" and result.tool_calls == 1
    assert seen == [False]
