"""离线验证固定并行、Send、结果归并、预算与安全流式输出。"""

import json
from operator import add
from threading import Barrier, Event, Lock
from typing import Annotated, TypedDict
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage
from langchain_core.tools import StructuredTool
from langgraph.errors import InvalidUpdateError
from langgraph.graph import END, START, StateGraph

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import ErrorKind, RequestError
from stm32_diagnostic_agent.execution import request_with_retry
from stm32_diagnostic_agent.rag.context import ContextBuilder
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow.parallel import ParallelWorkflowError, TaskResult, build_parallel_workflow

_NAMES = ("read_voltage", "read_temperature", "read_fault_code")
_KINDS = ("voltage", "temperature", "fault_code")
_PRIVATE = "private-workflow-fixture"


def _fixture(check=None):
    """为每个模拟设备工具注入一个可控检查，并复用白名单调用路径。"""
    calls = []
    lock = Lock()

    def make_tool(name):
        def run(device_id: str) -> dict:
            with lock:
                calls.append(name)
            if check is not None:
                check(name)
            return {"status": "ok", "simulated": True, "device_id": device_id,
                    "device_state": "normal", "unit": "V", "voltage_v": 3.3, "ignored": _PRIVATE}

        return StructuredTool.from_function(run, name=name, description="读取模拟诊断数据。")

    registry = ToolRegistry()
    for name in _NAMES:
        registry.register(make_tool(name))
    return registry, calls


def _input(*checks):
    """只提供模拟设备 ID 和明确选定的检查。"""
    return {"query": f"模拟诊断 {_PRIVATE}", "checks": checks, "device_id": "SIM-002"}


def _knowledge(simulated=True, *, status="disabled"):
    """构造阶段一检索器实际返回类型及带来源的知识块。"""
    chunk = RankedChunk(RetrievalResult(
        "chunk-1", _PRIVATE, 0.1, {"source": "mock.md", "simulated": simulated},
    ), 1)
    return ControlledResults([chunk], [chunk], [chunk], 1, status)


def test_fixed_edges_and_missing_reducer_conflict():
    """固定边扇出后合并；共享字段缺少 Reducer 时框架拒绝更新。"""
    class Shared(TypedDict):
        items: list[str]

    class Reduced(TypedDict):
        items: Annotated[list[str], add]

    def build(schema, joined):
        graph = StateGraph(schema)
        graph.add_node("split", lambda _state: {})
        graph.add_node("first", lambda _state: {"items": ["first"]})
        graph.add_node("second", lambda _state: {"items": ["second"]})
        graph.add_node("join", lambda state: joined.append(sorted(state["items"])) or {})
        graph.add_edge(START, "split")
        graph.add_edge("split", "first")
        graph.add_edge("split", "second")
        graph.add_edge(["first", "second"], "join")
        graph.add_edge("join", END)
        return graph.compile()

    joined = []
    result = build(Reduced, joined).invoke({"items": []})
    assert sorted(result["items"]) == ["first", "second"] and joined == [["first", "second"]]
    with pytest.raises(InvalidUpdateError, match="items"):
        build(Shared, []).invoke({"items": []})


@pytest.mark.parametrize("checks", [("voltage",), ("voltage", "temperature", "fault_code")])
def test_send_results_and_single_model_call(checks):
    """每个 Send 只追加自己的结果，保留原计划顺序。"""
    registry, calls = _fixture()
    invoke = Mock(return_value=AIMessage(content="模拟结论"))
    graph = build_parallel_workflow(invoke, registry)
    state = graph.invoke(_input(*checks))
    assert state["status"] == "completed" and state["model_call_count"] == 1
    assert len(calls) == len(checks) and invoke.call_count == 1
    assert [row.task_id for row in state["ordered_results"]] == [f"T{index:02}" for index in range(1, len(checks) + 1)]
    assert [row.task_type for row in state["ordered_results"]] == list(checks)
    assert len(state["task_results"]) == len(checks) and all(row.simulated for row in state["task_results"])
    assert state["visited_nodes"] == ["plan_diagnosis", "aggregate_results", "synthesize"]


def test_empty_batch_and_invalid_device_do_not_call_dependencies():
    """空列表受控汇总；缺失设备编号不会被推测。"""
    registry, calls = _fixture()
    invoke = Mock()
    graph = build_parallel_workflow(invoke, registry)
    state = graph.invoke(_input())
    assert state["status"] == "insufficient" and state["exit_reason"] == "no_tasks"
    assert state["visited_nodes"] == ["plan_diagnosis", "aggregate_results"]
    with pytest.raises(ParallelWorkflowError, match="invalid_device_id"):
        graph.invoke({"query": "诊断", "checks": ["voltage"]})
    assert not calls
    invoke.assert_not_called()


def test_actual_concurrency_and_fan_in_barrier(tmp_path):
    """用两轮 Barrier 证明实际并发为 3，模型入口验证全部 Worker 已完成。"""
    sync = Barrier(3, timeout=10)
    lock = Lock()
    active, peak, finished = 0, 0, 0

    def check(_name):
        nonlocal active, peak, finished
        with lock:
            active += 1
            peak = max(peak, active)
        sync.wait()
        with lock:
            active -= 1
            finished += 1

    def model(_messages):
        assert finished == 6 and active == 0
        return AIMessage(content="综合诊断")

    registry, _ = _fixture(check)
    events = []
    graph = build_parallel_workflow(model, registry, max_concurrency=3)
    state = graph.invoke(_input(*(_KINDS * 2)), progress=events.append, trace_local=True, trace_directory=tmp_path)
    assert state["status"] == "completed" and peak == 3
    assert sum(row["name"] == "aggregate_results" and row["event"] == "node_update" for row in events) == 1
    rows = [json.loads(line) for line in (tmp_path / f'{state["trace_id"]}.jsonl').read_text(encoding="utf-8").splitlines()]
    workers = [row for row in rows if row["name"] == "diagnostic_worker" and row["event"] == "end"]
    assert len(workers) == len({row["span_id"] for row in workers}) == 6
    assert all(row["parent_id"] == rows[0]["span_id"] for row in workers)
    assert all("duration_seconds" in row["metadata"] and row["metadata"]["status"] == "ok" for row in workers)
    assert {row["trace_id"] for row in rows} == {state["trace_id"]}
    assert _PRIVATE not in json.dumps(rows + events) and "SIM-002" not in json.dumps(rows + events)


def test_completion_order_does_not_change_sorted_business_result():
    """强制后计划任务先完成，验证 Reduce 结果仍按计划顺序。"""
    first_started, second_completed = Event(), Event()

    def check(name):
        if name == "read_voltage":
            first_started.set()
            assert second_completed.wait(10)
        else:
            assert first_started.wait(10)

    def on_event(row):
        if row["event"] == "end" and row.get("metadata", {}).get("task_id") == "T02":
            second_completed.set()

    registry, _ = _fixture(check)
    invoke = Mock(return_value=AIMessage(content="顺序稳定"))
    state = build_parallel_workflow(invoke, registry, max_concurrency=2).invoke(
        _input("voltage", "temperature"), progress=on_event,
    )
    assert [row.task_id for row in state["ordered_results"]] == ["T01", "T02"]


@pytest.mark.parametrize("ids", [("T01", "T01"), ("T01",), ("T01", "T99")])
def test_aggregate_detects_mismatched_worker_ids(ids, monkeypatch):
    """注入重复、缺失及额外结果，确认不会静默归并。"""
    assigned = iter(ids)
    lock = Lock()

    def worker(task, _runtime, **_dependencies):
        with lock:
            task_id = next(assigned, None)
        if task_id is None:
            return {"task_results": []}
        return {"task_results": [TaskResult(task_id, "voltage", "ok", 0, True, True)]}

    monkeypatch.setattr("stm32_diagnostic_agent.workflow.parallel.diagnostic_worker", worker)
    registry, _ = _fixture()
    with pytest.raises(ParallelWorkflowError, match="invalid_task_results"):
        build_parallel_workflow(Mock(), registry).invoke(_input("voltage", "voltage"))


def test_preflight_task_budget_rejects_whole_batch():
    """任务超过上限时既不分发部分工具，也不调用模型。"""
    registry, calls = _fixture()
    invoke = Mock()
    state = build_parallel_workflow(invoke, registry, max_tasks=1).invoke(_input("temperature", "voltage"))
    assert state["status"] == "budget_exhausted" and state["exit_reason"] == "task_budget"
    assert state["dispatched_count"] == 0 and state["ordered_results"] == [] and not calls
    invoke.assert_not_called()


def test_request_quota_is_atomic_and_retries_share_it():
    """并发首次请求最多占两个名额；重试经过同一额度。"""
    lock = Lock()
    sync = Barrier(3, timeout=10)
    requests = []

    def check(_name):
        sync.wait()

        def send(_timeout):
            with lock:
                requests.append(1)
            raise httpx.ConnectError("offline")

        request_with_retry("test", 5, send)

    registry, calls = _fixture(check)
    invoke = Mock()
    settings = ExecutionSettings(retry_base_delay=0, retry_max_delay=0)
    state = build_parallel_workflow(invoke, registry, settings=settings, max_requests=2).invoke(_input(*_KINDS))
    assert len(requests) == state["request_attempts"] == 2
    assert state["status"] == "budget_exhausted" and state["exit_reason"] == "request_budget"
    assert len(calls) == 3 and state["model_call_count"] == 0
    invoke.assert_not_called()


@pytest.mark.parametrize("failures, expected", [(1, "partial"), (2, "partial"), (3, "failed")])
def test_partial_and_all_failed_preserve_success(failures, expected):
    """已完成任务仅执行一次，失败任务不会变成已测证据。"""
    def check(name):
        if name in _NAMES[:failures]:
            raise RequestError(_PRIVATE, code="connection", kind=ErrorKind.NETWORK, retryable=True)

    registry, calls = _fixture(check)
    invoke = Mock(return_value=AIMessage(content="基于模拟读数"))
    state = build_parallel_workflow(invoke, registry).invoke(_input(*_KINDS))
    assert state["status"] == expected and sorted(calls) == sorted(_NAMES)
    assert len([item for item in state["ordered_results"] if item.status == "failed"]) == failures
    assert all(item.error_category == "network" and item.recoverable for item in state["ordered_results"][:failures])
    assert invoke.call_count == int(failures < 3)
    if failures < 3:
        payload = json.loads(invoke.call_args.args[0][1].text)
        assert len(payload["incomplete_checks"]) == failures
        assert len(payload["simulated_checks"]) == 3 - failures
        assert state["result"].startswith("部分检查")
    else:
        assert state["exit_reason"] == "all_tasks_failed"


def test_unexpected_worker_error_keeps_exception_chain():
    """意外错误由图抛出，入口保留异常链并提供受控分类。"""
    def check(_name):
        raise RuntimeError(_PRIVATE)

    registry, _ = _fixture(check)
    invoke = Mock()
    with pytest.raises(ParallelWorkflowError, match="internal_error") as failed:
        build_parallel_workflow(invoke, registry).invoke(_input("voltage"))
    assert isinstance(failed.value.__cause__, RuntimeError)
    invoke.assert_not_called()


def test_deadline_skips_queued_worker_and_discards_late_result():
    """用可注入时钟证明已经排队的第二项不会在过期后进入工具。"""
    now = [0.0]

    def check(_name):
        now[0] = 2

    registry, calls = _fixture(check)
    invoke = Mock()
    state = build_parallel_workflow(invoke, registry, settings=ExecutionSettings(task_timeout=1),
                                    clock=lambda: now[0], max_concurrency=1).invoke(_input("voltage", "temperature"))
    assert calls == ["read_voltage"]
    assert state["status"] == "timed_out" and state["exit_reason"] == "task_timeout"
    assert [item.started for item in state["ordered_results"]] == [True, False]
    assert not any(item.data for item in state["ordered_results"])
    invoke.assert_not_called()


def test_worker_tool_timeout_does_not_poison_other_workers():
    """单工具软超时只影响自己的 Execution 对象。"""
    now = [0.0]

    def check(name):
        if name == "read_voltage":
            now[0] += 2

    registry, _ = _fixture(check)
    invoke = Mock(return_value=AIMessage(content="保留另一项模拟读数"))
    state = build_parallel_workflow(
        invoke, registry, settings=ExecutionSettings(task_timeout=10, tool_timeout=1),
        clock=lambda: now[0], max_concurrency=1,
    ).invoke(_input("voltage", "temperature"))
    assert state["status"] == "partial"
    assert state["ordered_results"][0].error_category == "tool_timeout"
    assert state["ordered_results"][1].status == "ok" and invoke.call_count == 1


def test_knowledge_source_dedup_and_valid_citation():
    """相同 Chunk ID 只编号一次，保留来源的模拟标记和分项状态。"""
    registry, _ = _fixture()
    knowledge = Mock(return_value=_knowledge(status="fallback"))
    invoke = Mock(return_value=AIMessage(content="模拟资料中的说明 [S1]"))
    state = build_parallel_workflow(invoke, registry, knowledge=knowledge).invoke(_input("knowledge", "knowledge"))
    assert state["status"] == "partial" and len(state["sources"]) == len(state["cited_sources"]) == 1
    assert state["sources"][0].metadata["simulated"] is True and knowledge.call_count == 2
    payload = json.loads(invoke.call_args.args[0][1].text)
    assert [reference["id"] for reference in payload["references"]] == ["S1"]
    assert payload["simulated_reference_ids"] == ["S1"]
    assert all(row.error_category == "rerank_fallback" for row in state["ordered_results"])


@pytest.mark.parametrize("max_chars, answer, status, reason", [
    (2, "never", "insufficient", "no_evidence"),
    (6000, "虚构引用 [S999]", "failed", "invalid_citations"),
])
def test_omitted_or_invalid_evidence(max_chars, answer, status, reason):
    """空上下文跳过模型，无效引用不能进入已验证来源。"""
    invoke = Mock(return_value=AIMessage(content=answer))
    registry, _ = _fixture()
    state = build_parallel_workflow(invoke, registry, knowledge=lambda _query: _knowledge(),
                                    context_builder=ContextBuilder(max_chars)).invoke(_input("knowledge"))
    assert state["status"] == status and state["exit_reason"] == reason
    assert not state.get("cited_sources") and invoke.call_count == int(max_chars > 2)


def test_cli_parallel_stream_limits_and_safe_output(monkeypatch, capsys):
    """实际 CLI 使用单次图执行，旧选项的冲突组合显式报错。"""
    registry, calls = _fixture()
    model = Mock()
    model.invoke.return_value = AIMessage(content="模拟电压结果")
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", lambda _settings: model)
    monkeypatch.setattr(cli, "create_tool_registry", lambda: registry)
    assert cli.main(["模拟检查", "--parallel", "--task", "voltage", "--device-id", "SIM-002",
                     "--max-concurrency", "1", "--stream"]) == 0
    console = capsys.readouterr()
    result = json.loads(console.out)
    assert result["counts"]["executed"] == 1 and result["max_concurrency"] == 1 and len(calls) == 1
    assert "dispatch" in console.err and all(term not in console.err for term in ("SIM-002", _PRIVATE))
    assert _PRIVATE not in console.out
    for switches in (("--parallel", "--agent"), ("--parallel", "--trace-langsmith"), ("--task", "voltage")):
        with pytest.raises(SystemExit) as error:
            cli.main(["模拟检查", *switches])
        assert error.value.code == 2
