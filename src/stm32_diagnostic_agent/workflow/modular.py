"""以明确的 State 映射复用知识及并行子图，输出统一的结构化诊断。"""

import json
import time
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.runtime import Runtime
from langsmith import tracing_context
from pydantic import BaseModel

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ConfigurationError, LLMError, RequestError
from stm32_diagnostic_agent.execution import Execution, execution_scope
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.context import SourceReference
from stm32_diagnostic_agent.rag.hybrid import Mode
from stm32_diagnostic_agent.rag.prompt import INSUFFICIENT_PREFIX
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RerankedRetriever
from stm32_diagnostic_agent.rag.vector_store import VectorStoreError
from stm32_diagnostic_agent.schemas.diagnosis import DiagnosisAnalysis
from stm32_diagnostic_agent.schemas.modular import CheckResult, DiagnosisMode, ModularDiagnosisReport
from stm32_diagnostic_agent.tools.knowledge import open_knowledge_retriever
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow.diagnosis import source_simulated
from stm32_diagnostic_agent.workflow.graph import build_diagnosis_workflow
from stm32_diagnostic_agent.workflow.observability import TokenUsage, TraceRecorder, safe_outcome
from stm32_diagnostic_agent.workflow.parallel import ParallelRun, ParallelWorkflowError, TaskResult, TaskType, build_parallel_workflow

ModelMethod = Literal["json_mode", "function_calling", "prompt_json"]
_METHODS = ("json_mode", "function_calling", "prompt_json")
_LOCATION = ("source", "file_type", "chip_model", "page", "section_path", "start_line", "end_line")
_MODEL_CODES = {"structured_invalid", "structured_unsupported", "structured_request_rejected"}
_PARENT_NODES = ("validate_input", "knowledge_subgraph", "parallel_subgraph", "normalize_result", "validate_output",
                 "finalize")
_STREAM_NODES = frozenset((*_PARENT_NODES, "retrieve_knowledge", "generate_diagnosis", "insufficient_evidence",
                           "plan_diagnosis", "diagnostic_worker", "aggregate_results", "synthesize"))


class ModularInput(TypedDict):
    """父图输入。任务选项只映射给并行子图。"""

    query: str
    diagnosis_mode: DiagnosisMode
    checks: NotRequired[Sequence[TaskType]]
    device_id: NotRequired[str]


class ChildResult(TypedDict):
    """父图只接收已投影的子图路径、结果、状态和证据摘要。"""

    status: str
    exit_reason: str
    summary: str
    child_nodes: list[str]
    sources: list[dict]
    knowledge_chunk_ids: list[str]
    task_results: list[dict]
    contains_simulated_data: bool


class ModularState(ModularInput):
    """父图各节点覆盖各自的数据，子图 Reducer 留在子图内部。"""

    visited_nodes: NotRequired[list[str]]
    subgraph_result: NotRequired[ChildResult]
    report_data: NotRequired[dict]
    report: NotRequired[ModularDiagnosisReport]


@dataclass
class ModularRun(ParallelRun):
    """一个任务上的共享计数、截止时间、追踪及分析中间件。"""

    progress: Callable[[dict], None] | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    analysis: DiagnosisAnalysis | None = None
    knowledge_nodes: list[str] = field(default_factory=list)
    knowledge_evidence: tuple[SourceReference, ...] = ()


def _validate_input(state: ModularInput) -> dict:
    """验证显式子图选择和非空问题。"""
    query = state["query"].strip()
    mode = state["diagnosis_mode"]
    if not query or mode not in ("knowledge", "parallel"):
        raise ValueError("需要非空问题和有效的诊断模式。")
    if mode == "knowledge" and (state.get("checks") or state.get("device_id") is not None):
        raise ValueError("知识子图不接受设备任务。")
    return {"query": query, "visited_nodes": ["validate_input"]}


def _route(state: ModularState) -> Literal["knowledge_subgraph", "parallel_subgraph"]:
    """根据显式模式选择且只选择一张子图。"""
    return "knowledge_subgraph" if state["diagnosis_mode"] == "knowledge" else "parallel_subgraph"


def _invoke_graph(
    graph: CompiledStateGraph, inputs: dict, run: ModularRun, namespace: str, *,
    context=None, config=None, capture: Callable[[dict], None] | None = None,
) -> dict:
    """执行一次图；流式模式仅投影节点名，并从 values 保存最终状态。"""
    if run.progress is None and capture is None:
        return graph.invoke(inputs, config=config, context=context)
    result = None
    for mode, payload in graph.stream(inputs, config=config, context=context, stream_mode=["updates", "values"]):
        if mode == "values":
            result = payload
            if capture is not None:
                capture(payload)
        elif mode == "updates" and run.progress is not None:
            for name in payload.keys() & _STREAM_NODES:
                run.progress({"event": "node_update", "namespace": namespace, "name": name,
                              "trace_id": run.observer.trace_id})
    assert result is not None
    return result


def _model_adapter(run: ModularRun, factory: Callable[[], LLMClient], method: ModelMethod,
                   messages: Sequence[BaseMessage]) -> AIMessage:
    """使用一次已有供应商调用，供子图沿用原有状态和引用门槛。"""
    schema = json.dumps(DiagnosisAnalysis.model_json_schema(), ensure_ascii=False)
    instruction = (
        "只返回符合以下 JSON Schema 的诊断分析。possible_causes 仅作待验证假设，"
        "troubleshooting 为排查建议，reference_ids 仅列实际引用且已提供的证据编号。"
        "证据不足时设置 data_insufficient。风险级别仅用于模拟诊断，不代表安全承诺。"
        f"\nJSON Schema: {schema}"
    )
    if messages and isinstance(messages[0], SystemMessage):
        request = [SystemMessage(content=messages[0].text + "\n" + instruction), *messages[1:]]
    else:
        request = [SystemMessage(content=instruction), *messages]
    client = factory()
    try:
        if method == "prompt_json":
            raw = client.invoke(request)
            run.usage.record(raw)
            if (not isinstance(raw.content, str) or raw.tool_calls or raw.invalid_tool_calls
                    or raw.response_metadata.get("finish_reason") in ("length", "content_filter")):
                raise ValueError("回复不是完整 JSON 文本")
            analysis = DiagnosisAnalysis.model_validate_json(raw.content)
        else:
            value = client.invoke_structured(request, DiagnosisAnalysis, method=method, on_response=run.usage.record)
            analysis = DiagnosisAnalysis.model_validate(value.model_dump() if isinstance(value, BaseModel) else value)
    except ValueError:
        raise LLMError("结构化诊断字段或 JSON 校验失败。", code="structured_invalid") from None
    run.analysis = analysis
    # 子图原有引用校验同时检查字段中的引用及模型显式列出的编号。
    text = "\n".join([
        analysis.summary, *analysis.possible_causes, *analysis.troubleshooting,
        *(f"[{label}]" for label in analysis.reference_ids),
    ])
    return AIMessage(content=f"{INSUFFICIENT_PREFIX}：{text}" if analysis.data_insufficient else text)


def _source(reference: SourceReference) -> dict:
    """从程序来源映射投影位置和模拟标记。"""
    return {"reference_id": reference.reference_id, "chunk_id": reference.chunk_id,
            "metadata": {key: reference.metadata[key] for key in _LOCATION if key in reference.metadata},
            "simulated": source_simulated(reference)}


def _check(item: TaskResult) -> dict:
    """提取分项执行结果，只在工具成功后投影实际模拟读数。"""
    reading = None
    if item.status == "ok" and item.data and item.simulated is True:
        reading = {key: item.data[key] for key in ("device_id", "temperature_c", "voltage_v", "fault_code")
                   if key in item.data}
        reading["state"] = item.data.get("device_state")
    return {"task_id": item.task_id, "task_type": item.task_type, "status": item.status,
            "started": item.started, "simulated": item.simulated, "duration_seconds": item.duration_seconds,
            "error_category": item.error_category, "reading": reading,
            "chunk_ids": list(dict.fromkeys(chunk.hit.chunk_id for chunk in item.chunks))}


def _pack(status: str, reason: str, summary: str, nodes: list[str], *,
          cited: Sequence[SourceReference] = (), submitted: Sequence[SourceReference] = (),
          tasks: Sequence[TaskResult] = ()) -> ChildResult:
    """构造子图到父图的允许列表，省略内部消息、原文和运行依赖。"""
    task_results = [_check(item) for item in tasks]
    return {"status": status, "exit_reason": reason, "summary": summary, "child_nodes": nodes,
            "sources": [_source(ref) for ref in cited], "task_results": task_results,
            "knowledge_chunk_ids": list(dict.fromkeys(ref.chunk_id for ref in submitted)),
            "contains_simulated_data": any(row["reading"] is not None for row in task_results)
            or any(source_simulated(ref) is True for ref in submitted)}


def _knowledge_child(
    query: str, run: ModularRun, *, storage: Callable[[], AbstractContextManager[RerankedRetriever]],
    style: Mode, filters: Mapping[str, str] | None, model: Callable[[Sequence[BaseMessage]], AIMessage],
) -> ChildResult:
    """只传 query 给知识图并保留原有有证据和无证据分支。"""
    @contextmanager
    def node_scope(name: str):
        """以子图为父 span 记录知识节点，并在昂贵操作前检查同一截止时间。"""
        with run.observer.span("node", name):
            run.knowledge_nodes.append(name)
            run.execution.remaining()
            if name == "retrieve_knowledge":
                run.start_check()
            yield
            run.execution.remaining()

    def invoke(messages: Sequence[BaseMessage]) -> AIMessage:
        """只在知识图选择生成时计入逻辑模型调用。"""
        with run.observer.span("model", "generate_diagnosis"):
            run.check_budget()
            run.model_calls += 1
            return model(messages)

    def capture(state: dict) -> None:
        """只留已提交的知识证据索引，为后续节点失败保留来源状态。"""
        context = state.get("diagnosis_context", {}).get("references")
        if context is not None:
            run.knowledge_evidence = tuple(context.sources.values())

    with execution_scope(run.execution), storage() as retriever:
        graph = build_diagnosis_workflow(None, retriever, mode=style, metadata_filter=filters,
                                         invoke=invoke, node_scope=node_scope)
        result = _invoke_graph(graph, {"query": query}, run, "knowledge", capture=capture)
    citations = result["sources"]
    status = {"answered": "completed", "insufficient": "insufficient", "failed": "failed"}[result["status"]]
    reason = {"completed": "completed", "insufficient": "no_evidence", "failed": "invalid_citations"}[status]
    if status == "insufficient" and result["diagnosis_context"]["references"].sources:
        reason = "insufficient_evidence"
    if status == "completed" and result["rerank_status"] == "fallback":
        status, reason = "partial", "rerank_fallback"
    return _pack(status, reason, result["result"], result["visited_nodes"], cited=citations.cited,
                 submitted=tuple(result["diagnosis_context"]["references"].sources.values()))


def _parallel_child(state: ModularInput, run: ModularRun, graph: CompiledStateGraph, width: int) -> ChildResult:
    """映射并行输入并复用编译子图，运行上下文直接继承父任务。"""
    inputs = {"query": state["query"], "checks": state.get("checks", [])}
    if "device_id" in state:
        inputs["device_id"] = state["device_id"]
    result = _invoke_graph(graph, inputs, run, "parallel", context=run, config={"max_concurrency": width})
    return _pack(result["status"], result["exit_reason"], result["result"], result["visited_nodes"],
                 cited=result.get("cited_sources", ()), submitted=result["sources"], tasks=result["ordered_results"])


def _run_child(state: ModularState, run: ModularRun, child: Callable[[], ChildResult]) -> dict:
    """把子图异常转换为受控状态，同时保留实际计数和追踪。"""
    name = _route(state)
    with run.observer.span("subgraph", name) as span:
        try:
            run.execution.remaining()
            result = child()
        except BudgetExceeded as error:
            status = "timed_out" if error.code == "task_timeout" else "budget_exhausted"
            result = _pack(status, error.code, "诊断执行预算已耗尽。", run.knowledge_nodes,
                           submitted=run.knowledge_evidence)
        except (ConfigurationError, RequestError, VectorStoreError, ParallelWorkflowError) as error:
            if isinstance(error, ConfigurationError):
                reason = "configuration"
            elif isinstance(error, VectorStoreError):
                reason = "storage"
            elif isinstance(error, LLMError) and error.code in _MODEL_CODES:
                reason = error.code
            elif isinstance(error, ParallelWorkflowError):
                reason = error.code
            else:
                reason = "model_error" if run.model_calls else "retrieval_error"
            result = _pack("failed", reason, "子图诊断未能完成。", run.knowledge_nodes,
                           submitted=run.knowledge_evidence)
        except Exception:
            result = _pack("failed", "internal_error", "子图发生内部错误。", run.knowledge_nodes,
                           submitted=run.knowledge_evidence)
        span.outcome.update(safe_outcome(result))
        return {"subgraph_result": result, "visited_nodes": [*state["visited_nodes"], name]}


def _execution_report(state: ModularState, run: ModularRun) -> dict:
    """只从运行时统计计算可信执行元数据。"""
    model_attempts = run.execution.model_request_attempts + run.model_request_attempts
    return {"parent_nodes": state["visited_nodes"], "child_nodes": state["subgraph_result"]["child_nodes"],
            "model_calls": run.model_calls, "model_request_attempts": model_attempts,
            "checks_started": run.checks_started, "http_request_attempts": run.request_attempts,
            "max_requests": run.max_requests, "elapsed_seconds": run.execution.clock() - run.execution.started,
            "token_usage": run.usage.summary(max(run.model_calls, model_attempts)), "trace_id": run.observer.trace_id,
            "trace_file": str(run.observer.path) if run.observer.local_status == "enabled" else None}


def _normalize_result(state: ModularState, run: ModularRun) -> dict:
    """按已验证引用及执行结果生成报告草稿。"""
    child = state["subgraph_result"]
    status, reason, summary = child["status"], child["exit_reason"], child["summary"]
    analysis = None
    if run.analysis is not None and status in ("completed", "partial", "insufficient"):
        analysis = run.analysis.model_dump()
        analysis["reference_ids"] = [ref["reference_id"] for ref in child["sources"]]
        if status in ("partial", "insufficient"):
            analysis.update(data_insufficient=True, risk_level="unknown")
        summary = analysis["summary"]
    limitations = []
    if status != "completed":
        limitations.append(child["summary"] if analysis is None else "诊断只覆盖实际取得的部分证据。")
    if child["contains_simulated_data"]:
        limitations.append("模拟读数或模拟资料仅供演示。")
    return {"report_data": {
        "query": state["query"], "diagnosis_mode": state["diagnosis_mode"], "status": status, "exit_reason": reason,
        "summary": summary, "analysis": analysis, "sources": child["sources"], "task_results": child["task_results"],
        "evidence": {"knowledge_chunk_ids": child["knowledge_chunk_ids"],
                     "device_task_ids": [task["task_id"] for task in child["task_results"] if task["reading"] is not None]},
        "limitations": limitations, "contains_simulated_data": child["contains_simulated_data"],
        "execution": _execution_report(state, run),
    }}


def _validate_output(state: ModularState, run: ModularRun) -> dict:
    """用 Pydantic 校验统一报告，坏数据只产生受控失败。"""
    try:
        report = ModularDiagnosisReport.model_validate(state["report_data"])
        report.model_dump_json()
    except (TypeError, ValueError):
        child = state["subgraph_result"]
        tasks = []
        for raw in child["task_results"]:
            try:
                tasks.append(CheckResult.model_validate(raw))
            except ValueError:
                continue
        report = ModularDiagnosisReport(
            query=state["query"], diagnosis_mode=state["diagnosis_mode"], status="failed",
            exit_reason="output_validation", summary="统一报告校验失败。", analysis=None, sources=[], task_results=tasks,
            evidence={"knowledge_chunk_ids": child["knowledge_chunk_ids"],
                      "device_task_ids": [task.task_id for task in tasks if task.reading is not None]},
            limitations=["未采用无法通过校验的报告数据。"],
            contains_simulated_data=child["contains_simulated_data"],
            execution=_execution_report(state, run),
        )
    return {"report": report}


def _finalize(state: ModularState, run: ModularRun) -> dict:
    """刷新可信计数，并对跨过共同截止时间的分析按超时处理。"""
    report = state["report"]
    update = {"execution": _execution_report(state, run)}
    if report.status in ("completed", "partial", "insufficient") and run.execution.clock() >= run.execution.deadline:
        update.update(status="timed_out", exit_reason="task_timeout", summary="诊断执行预算已耗尽。", analysis=None,
                      limitations=[*report.limitations, "到达整体截止时间。"])
    return {"report": ModularDiagnosisReport.model_validate({**report.model_dump(), **update})}


@dataclass(frozen=True)
class ModularWorkflow:
    """为每次父图任务创建且只创建一个总预算和 Trace。"""

    graph: CompiledStateGraph
    settings: ExecutionSettings
    clock: Callable[[], float]
    max_requests: int

    def invoke(self, inputs: ModularInput, *, progress: Callable[[dict], None] | None = None,
               trace_local: bool = False, trace_directory: Path = Path("logs/traces")) -> ModularDiagnosisReport:
        """返回可直接序列化的报告，流式回调仅收到安全事件。"""
        observer = TraceRecorder(self.clock, local=trace_local, cloud=False,
                                 directory=trace_directory, progress=progress)
        execution = Execution(self.settings, clock=self.clock)
        run = ModularRun(execution, observer, self.max_requests, progress=progress)
        execution.admit_request = run.admit_request

        def on_retry(event):
            """归集知识子图的实际 HTTP 重试事件。"""
            observer.request_retry(event.service, event.attempt, event.kind, event.delay)

        execution.on_retry = on_retry
        with tracing_context(enabled=False, parent=False), observer.span("task", "modular") as span:
            report = _invoke_graph(self.graph, inputs, run, "parent", context=run)["report"]
            span.outcome.update(safe_outcome(report.model_dump()))
        return report


def build_modular_workflow(
    llm_factory: Callable[[], LLMClient], registry: ToolRegistry, *,
    open_retriever: Callable[[], AbstractContextManager[RerankedRetriever]] = open_knowledge_retriever,
    parallel_knowledge: Callable[[str], ControlledResults] | None = None,
    style: Mode = "hybrid", filters: Mapping[str, str] | None = None,
    method: ModelMethod = "json_mode", settings: ExecutionSettings | None = None,
    clock: Callable[[], float] = time.monotonic, max_concurrency: int = 3, max_tasks: int = 8, max_requests: int = 24,
) -> ModularWorkflow:
    """编译父图及并行子图，知识 Retriever 在选中知识分支后才打开。"""
    if method not in _METHODS:
        raise ValueError("不支持的结构化输出方式。")
    # 并行图的模型函数在构图时注入，由同步调用上下文取得当前任务。
    current_run: ContextVar[ModularRun] = ContextVar("modular_parallel_run")

    def parallel_model(messages):
        """复用并行图的原有综合节点与请求计数。"""
        return _model_adapter(current_run.get(), llm_factory, method, messages)

    parallel = build_parallel_workflow(parallel_model, registry, knowledge=parallel_knowledge,
                                       max_tasks=max_tasks, max_requests=max_requests, max_concurrency=max_concurrency)

    def knowledge_node(state: ModularState, runtime: Runtime[ModularRun]):
        """知识图只接收 query，由程序绑定检索及模型配置。"""
        run = runtime.context
        return _run_child(state, run, lambda: _knowledge_child(
            state["query"], run, storage=open_retriever, style=style, filters=filters,
            model=lambda messages: _model_adapter(run, llm_factory, method, messages),
        ))

    def parallel_node(state: ModularState, runtime: Runtime[ModularRun]):
        """绑定当前任务，避免并发调用之间共享模型分析或运行依赖。"""
        run = runtime.context
        token = current_run.set(run)
        try:
            return _run_child(state, run, lambda: _parallel_child(state, run, parallel.graph, max_concurrency))
        finally:
            current_run.reset(token)

    def local_node(name, execute):
        """记录父图确定性节点，并仅追加这一节点的执行记录。"""
        def node(state: ModularState, runtime: Runtime[ModularRun]):
            with runtime.context.observer.span("node", name):
                nodes = [*state.get("visited_nodes", []), name]
                return {**execute({**state, "visited_nodes": nodes}, runtime.context), "visited_nodes": nodes}

        return node

    graph = StateGraph(ModularState, input_schema=ModularInput, context_schema=ModularRun)
    graph.add_node("validate_input", local_node("validate_input", lambda state, _run: _validate_input(state)))
    graph.add_node("knowledge_subgraph", knowledge_node)
    graph.add_node("parallel_subgraph", parallel_node)
    graph.add_node("normalize_result", local_node("normalize_result", _normalize_result))
    graph.add_node("validate_output", local_node("validate_output", _validate_output))
    graph.add_node("finalize", local_node("finalize", _finalize))
    graph.add_edge(START, "validate_input")
    graph.add_conditional_edges("validate_input", _route)
    graph.add_edge("knowledge_subgraph", "normalize_result")
    graph.add_edge("parallel_subgraph", "normalize_result")
    graph.add_edge("normalize_result", "validate_output")
    graph.add_edge("validate_output", "finalize")
    graph.add_edge("finalize", END)
    return ModularWorkflow(graph.compile(), settings or ExecutionSettings(), clock, max_requests)
