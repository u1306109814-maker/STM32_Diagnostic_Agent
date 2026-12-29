"""离线验证子图映射、一次结构化推理、可信报告及父子图预算。"""

import json
from contextlib import contextmanager
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.graph import END, START, StateGraph

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.execution import request_with_retry
from stm32_diagnostic_agent.llm.client import LLMClient
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.schemas.diagnosis import DiagnosisAnalysis
from stm32_diagnostic_agent.schemas.modular import ModularDiagnosisReport
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow import modular
from stm32_diagnostic_agent.workflow.modular import build_modular_workflow

_PRIVATE = "private-modular-fixture"


def _analysis(**overrides):
    """生成完整模型分析或覆盖指定字段测试验证。"""
    return {
        "risk_level": "low", "possible_causes": ["可能是时钟未建立"], "troubleshooting": ["检查时钟配置"],
        "summary": "检查时钟配置、复位及串口初始化。", "data_insufficient": False, "reference_ids": ["S1"],
        **overrides,
    }


def _retrieved(*, empty=False, simulated=True, status="disabled"):
    """构造阶段一真实数据结构，引用位置只来自检索对象。"""
    chunks = [] if empty else [RankedChunk(RetrievalResult(
        "chunk-001", _PRIVATE, 0.8, {"source": "guide.md", "page": 4, "simulated": simulated, "private": _PRIVATE},
        "rrf",
    ), 1)]
    return ControlledResults(chunks, chunks, chunks, len(_PRIVATE), status)


def _storage(retriever):
    """按生产 Retriever 生命周期形状注入离线对象。"""
    @contextmanager
    def open_retriever():
        yield retriever

    return open_retriever


def _llm(value=None, *, http=False):
    """模拟结构化客户端，并通过 raw 回调报告实际一次模型回复。"""
    client = Mock()

    def structured(_messages, schema, *, method, on_response):
        assert schema is DiagnosisAnalysis and method in ("json_mode", "function_calling")

        def send(_timeout):
            on_response(AIMessage(content="", id="structured-1", usage_metadata={
                "input_tokens": 7, "output_tokens": 3, "total_tokens": 10,
            }))
            return _analysis() if value is None else value

        return request_with_retry("llm", 3, send) if http else send(None)

    client.invoke_structured.side_effect = structured
    return client


def _registry():
    """注入实际执行计数可见的模拟设备工具。"""
    registry = ToolRegistry()
    calls = []

    def voltage(device_id: str) -> dict:
        calls.append(device_id)
        return {"status": "ok", "simulated": True, "device_id": device_id, "device_state": "normal", "voltage_v": 3.3}

    registry.register(StructuredTool.from_function(voltage, name="read_voltage", description="读取模拟电压。"))
    return registry, calls


def test_native_shared_state_and_nested_stream():
    """直接注册共享 State 子图，验证 subgraphs=True 下的路径和共享覆盖。"""
    class Shared(TypedDict):
        text: str

    child = StateGraph(Shared)
    child.add_node("child_node", lambda state: {"text": state["text"] + " child"})
    child.add_edge(START, "child_node")
    child.add_edge("child_node", END)
    parent = StateGraph(Shared)
    parent.add_node("nested", child.compile())
    parent.add_edge(START, "nested")
    parent.add_edge("nested", END)
    graph = parent.compile()
    events = list(graph.stream({"text": "input"}, stream_mode="updates", subgraphs=True))
    assert any(path and path[0].startswith("nested:") and "child_node" in update for path, update in events)
    assert any(not path and update["nested"]["text"] == "input child" for path, update in events)


def test_native_mapped_state_adds_only_delta():
    """包装节点只映射选中输入，并向父图 Reducer 提交一个新增条目。"""
    class Child(TypedDict):
        value: str

    class Parent(TypedDict):
        text: str
        notes: Annotated[list[str], add]

    child = StateGraph(Child)
    child.add_node("convert", lambda state: {"value": state["value"].upper()})
    child.add_edge(START, "convert")
    child.add_edge("convert", END)
    compiled = child.compile()

    def mapped(state: Parent):
        result = compiled.invoke({"value": state["text"]})
        return {"notes": [result["value"]]}

    parent = StateGraph(Parent)
    parent.add_node("mapped", mapped)
    parent.add_edge(START, "mapped")
    parent.add_edge("mapped", END)
    result = parent.compile().invoke({"text": "hello", "notes": ["previous"]})
    assert result == {"text": "hello", "notes": ["previous", "HELLO"]}


def test_knowledge_child_single_structured_call_and_verified_source(tmp_path):
    """知识分支只执行一次，实际追踪父子层级且不泄露原文。"""
    client = _llm()
    retriever = Mock()
    retriever.search.return_value = _retrieved()
    parallel = Mock(side_effect=AssertionError("不应选择并行"))
    graph = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=_storage(retriever),
                                   parallel_knowledge=parallel, style="keyword", filters={"source": "guide.md"})
    events = []
    report = graph.invoke({"query": "启动故障", "diagnosis_mode": "knowledge"},
                          progress=events.append, trace_local=True, trace_directory=tmp_path)
    assert report.status == "completed" and report.exit_reason == "completed"
    retriever.search.assert_called_once_with("启动故障", mode="keyword", metadata_filter={"source": "guide.md"})
    parallel.assert_not_called()
    client.invoke_structured.assert_called_once()
    client.invoke.assert_not_called()
    assert report.sources[0].metadata == {"source": "guide.md", "page": 4}
    assert report.contains_simulated_data and report.sources[0].simulated
    assert report.execution.model_calls == 1 and report.execution.token_usage.total_tokens == 10
    assert report.execution.parent_nodes == [
        "validate_input", "knowledge_subgraph", "normalize_result", "validate_output", "finalize",
    ]
    assert report.execution.child_nodes == ["validate_input", "retrieve_knowledge", "generate_diagnosis", "finalize"]
    assert any(row.get("namespace") == "knowledge" and row["name"] == "retrieve_knowledge" for row in events)
    rows = [json.loads(line) for line in Path(report.execution.trace_file).read_text(encoding="utf-8").splitlines()]
    root = next(row for row in rows if row["kind"] == "task")
    subgraph = next(row for row in rows if row["kind"] == "subgraph")
    retrieve = next(row for row in rows if row["name"] == "retrieve_knowledge")
    assert subgraph["parent_id"] == root["span_id"] and retrieve["parent_id"] == subgraph["span_id"]
    assert all(row["trace_id"] == report.execution.trace_id for row in rows)
    assert _PRIVATE not in json.dumps(events + rows) and _PRIVATE not in report.model_dump_json()
    assert ModularDiagnosisReport.model_validate_json(report.model_dump_json()) == report


def test_no_knowledge_evidence_skips_model_and_preserves_path():
    """空知识结果沿用已有无证据分支。"""
    retriever, factory = Mock(), Mock()
    retriever.search.return_value = _retrieved(empty=True)
    graph = build_modular_workflow(factory, ToolRegistry(), open_retriever=_storage(retriever))
    report = graph.invoke({"query": "没有资料", "diagnosis_mode": "knowledge"})
    assert report.status == "insufficient" and report.analysis is None
    assert "insufficient_evidence" in report.execution.child_nodes and report.execution.model_calls == 0
    factory.assert_not_called()


def test_parallel_child_preserves_task_status_and_analysis_without_knowledge_graph():
    """缺失工具仅影响一个分项，实际设备读数及一次模型用量仍保留。"""
    registry, calls = _registry()
    client = _llm(_analysis(reference_ids=[]))
    forbidden = Mock(side_effect=AssertionError("不应打开知识诊断子图"))
    graph = build_modular_workflow(lambda: client, registry, open_retriever=forbidden, max_concurrency=1)
    progress = []
    report = graph.invoke({"query": "模拟电压", "diagnosis_mode": "parallel",
                           "checks": ["voltage", "temperature"], "device_id": "SIM-002"}, progress=progress.append)
    forbidden.assert_not_called()
    assert report.status == "partial" and report.exit_reason == "partial_checks"
    assert calls == ["SIM-002"] and client.invoke_structured.call_count == 1
    assert [item.status for item in report.task_results] == ["ok", "failed"]
    assert report.task_results[0].reading.voltage_v == 3.3 and report.task_results[0].reading.simulated
    assert report.task_results[1].error_category == "configuration" and not report.task_results[1].started
    assert report.evidence.device_task_ids == ["T01"] and report.analysis.risk_level == "unknown"
    assert report.execution.checks_started == 1 and report.execution.token_usage.total_tokens == 10
    assert any(event.get("namespace") == "parallel" and event["name"] == "aggregate_results" for event in progress)


@pytest.mark.parametrize("bad", [
    {"summary": "字段缺失"}, _analysis(data_insufficient="false"), _analysis(summary=7),
])
def test_invalid_structured_fields_fail_without_format_retry(bad):
    """缺少字段或类型错误进入安全状态，保持一次逻辑调用。"""
    client = _llm(bad)
    retriever = Mock()
    retriever.search.return_value = _retrieved()
    report = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=_storage(retriever)).invoke(
        {"query": "启动故障", "diagnosis_mode": "knowledge"},
    )
    assert report.status == "failed" and report.exit_reason == "structured_invalid" and report.analysis is None
    assert report.evidence.knowledge_chunk_ids == ["chunk-001"] and not report.sources
    assert report.execution.token_usage.total_tokens == 10 and report.execution.model_calls == 1
    client.invoke_structured.assert_called_once()
    client.invoke.assert_not_called()


def test_json_prompt_explicit_compatibility_and_invalid_json():
    """显式选择提示 JSON，成功及非法 JSON 均走单次普通 API 请求。"""
    retriever = Mock()
    retriever.search.return_value = _retrieved()
    client = Mock()
    client.invoke.side_effect = [
        AIMessage(content=json.dumps(_analysis())),
        AIMessage(content='{"summary":'),
    ]
    graph = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=_storage(retriever), method="prompt_json")
    args = {"query": "启动故障", "diagnosis_mode": "knowledge"}
    assert graph.invoke(args).status == "completed"
    assert graph.invoke(args).exit_reason == "structured_invalid"
    assert client.invoke.call_count == 2
    client.invoke_structured.assert_not_called()


def test_parallel_unsupported_structure_preserves_readings():
    """供应商拒绝方式时明确失败，已有设备事实仍进入报告。"""
    registry, calls = _registry()
    client = Mock()
    client.invoke_structured.side_effect = LLMError("unsupported", code="structured_request_rejected")
    report = build_modular_workflow(lambda: client, registry, method="function_calling").invoke(
        {"query": "电压检查", "diagnosis_mode": "parallel", "checks": ["voltage"], "device_id": "SIM-002"},
    )
    assert report.exit_reason == "structured_request_rejected" and report.status == "failed"
    assert calls == ["SIM-002"] and report.task_results[0].reading.voltage_v == 3.3
    assert client.invoke_structured.call_args.kwargs["method"] == "function_calling" and report.analysis is None
    client.invoke.assert_not_called()


def test_unknown_reference_never_becomes_verified_source():
    """结构化正文或编号中的虚构引用沿用原子图引用校验。"""
    client = _llm(_analysis(reference_ids=["S999"]))
    retriever = Mock()
    retriever.search.return_value = _retrieved()
    report = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=_storage(retriever)).invoke(
        {"query": "启动", "diagnosis_mode": "knowledge"},
    )
    assert report.status == "failed" and report.exit_reason == "invalid_citations"
    assert report.analysis is None and not report.sources and report.evidence.knowledge_chunk_ids == ["chunk-001"]


def test_parent_child_share_http_budget_and_track_real_model_attempts():
    """知识检索及模型 HTTP 请求受同一父任务额度管理。"""
    client = _llm(http=True)
    retriever = Mock()
    retriever.search.side_effect = lambda *_args, **_opts: request_with_retry(
        "embedding", 3, lambda _timeout: _retrieved(simulated=False),
    )
    args = {"query": "检索启动", "diagnosis_mode": "knowledge"}
    limited = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=_storage(retriever), max_requests=1)
    report = limited.invoke(args)
    assert report.status == "budget_exhausted" and report.exit_reason == "request_budget"
    assert report.execution.http_request_attempts == 1 and report.execution.model_calls == 0
    client.invoke_structured.assert_not_called()
    allowed = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=_storage(retriever), max_requests=2)
    report = allowed.invoke(args)
    assert report.status == "completed" and not report.contains_simulated_data
    assert report.execution.http_request_attempts == 2 and report.execution.model_request_attempts == 1
    assert report.execution.token_usage.known_attempts == 1


def test_parallel_http_worker_uses_parent_budget_and_one_model_http_attempt():
    """并行分支保留共享限额、实际检查次数和已统计模型请求。"""
    client = _llm(http=True)
    registry = ToolRegistry()
    readings = []

    def voltage(device_id: str) -> dict:
        return request_with_retry("test", 2, lambda _timeout: readings.append(device_id)
                                  or {"status": "ok", "simulated": True, "device_id": device_id, "voltage_v": 3.3})

    registry.register(StructuredTool.from_function(voltage, name="read_voltage", description="读取模拟电压。"))
    args = {"query": "模拟同时检索", "diagnosis_mode": "parallel", "checks": ["knowledge", "voltage"],
            "device_id": "SIM-002"}
    graph = build_modular_workflow(lambda: client, registry, parallel_knowledge=lambda _query: _retrieved(),
                                   max_requests=2, max_concurrency=2)
    report = graph.invoke(args)
    assert report.status == "completed" and report.execution.http_request_attempts == 2
    assert report.execution.model_request_attempts == 1 and report.execution.checks_started == 2
    assert report.execution.token_usage.total_tokens == 10 and readings == ["SIM-002"]


def test_knowledge_opens_under_same_monotonic_deadline():
    """子图依赖准备花费的时间也占父任务预算。"""
    now = [0.0]
    client, retriever = Mock(), Mock()

    @contextmanager
    def open_slow():
        now[0] += 2
        yield retriever

    graph = build_modular_workflow(lambda: client, ToolRegistry(), open_retriever=open_slow,
                                   settings=ExecutionSettings(task_timeout=1), clock=lambda: now[0])
    report = graph.invoke({"query": "模拟超时", "diagnosis_mode": "knowledge"})
    assert report.status == "timed_out" and report.execution.elapsed_seconds == 2
    retriever.search.assert_not_called()
    client.invoke_structured.assert_not_called()


def test_child_internal_error_is_controlled():
    """未知异常不回显异常正文，也不能伪装成诊断成功。"""
    retriever = Mock()
    retriever.search.side_effect = RuntimeError(_PRIVATE)
    report = build_modular_workflow(Mock(), ToolRegistry(), open_retriever=_storage(retriever)).invoke(
        {"query": "启动故障", "diagnosis_mode": "knowledge"},
    )
    assert report.status == "failed" and report.exit_reason == "internal_error"
    assert _PRIVATE not in report.model_dump_json()


def test_real_client_reuses_structured_parser_and_raw_usage(settings, monkeypatch):
    """运行阶段一真实客户端封装，断言 SDK 绑定、原始用量和非法 JSON 分支。"""
    model = Mock()
    raw = AIMessage(content='{"bad":', usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3})
    model.with_structured_output.return_value.invoke.return_value = {"raw": raw, "parsed": None, "parsing_error": None}
    monkeypatch.setattr("stm32_diagnostic_agent.llm.client.create_chat_model", lambda _cfg: model)
    retriever = Mock()
    retriever.search.return_value = _retrieved()
    report = build_modular_workflow(lambda: LLMClient(settings), ToolRegistry(), open_retriever=_storage(retriever)).invoke(
        {"query": "启动故障", "diagnosis_mode": "knowledge"},
    )
    assert report.status == "failed" and report.exit_reason == "structured_invalid"
    assert report.execution.model_request_attempts == 1 and report.execution.http_request_attempts == 1
    assert report.execution.token_usage.total_tokens == 3
    assert model.with_structured_output.call_args.args == (DiagnosisAnalysis,)
    assert model.with_structured_output.call_args.kwargs["method"] == "json_mode"
    assert model.with_structured_output.call_args.kwargs["max_tokens"] == 16_000


def test_output_validation_preserves_real_parallel_checks(monkeypatch):
    """统一草稿坏字段导致结构化失败，但保留独立通过校验的检查事实。"""
    normalize = modular._normalize_result

    def invalid(state, run):
        update = normalize(state, run)
        update["report_data"]["status"] = "model-imagined-status"
        return update

    monkeypatch.setattr(modular, "_normalize_result", invalid)
    registry, calls = _registry()
    client = _llm(_analysis(reference_ids=[]))
    report = build_modular_workflow(lambda: client, registry).invoke(
        {"query": "模拟电压", "diagnosis_mode": "parallel", "checks": ["voltage"], "device_id": "SIM-002"},
    )
    assert report.status == "failed" and report.exit_reason == "output_validation" and report.analysis is None
    assert report.task_results[0].reading.voltage_v == 3.3 and calls == ["SIM-002"]
    assert client.invoke_structured.call_count == 1


def test_cli_modular_report_and_conflicting_options(monkeypatch, capsys):
    """CLI 输出统一报告，真空任务离线且冲突参数明示拒绝。"""
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    load = Mock(side_effect=AssertionError("空任务不应加载模型配置"))
    monkeypatch.setattr(cli, "load_settings", load)
    assert cli.main(["离线检查", "--modular", "--diagnosis-mode", "parallel"]) == 0
    display = json.loads(capsys.readouterr().out)
    assert display["status"] == "insufficient" and display["exit_reason"] == "no_tasks"
    assert display["execution"]["model_calls"] == 0
    load.assert_not_called()
    for args in (("--modular",), ("--diagnosis-mode", "parallel"),
                 ("--modular", "--diagnosis-mode", "knowledge", "--task", "voltage"),
                 ("--modular", "--diagnosis-mode", "parallel", "--rerank")):
        with pytest.raises(SystemExit) as error:
            cli.main(["非法组合", *args])
        assert error.value.code == 2
