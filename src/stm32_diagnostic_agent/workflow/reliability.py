"""LangGraph 诊断任务的运行上下文、重试及同步工具预算。"""

import time
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, ExitStack, nullcontext
from dataclasses import dataclass, field
from hashlib import sha256
from pathlib import Path
from uuid import uuid4

from langchain_core.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.errors import GraphRecursionError
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.tool_node import ToolCallRequest
from langgraph.types import Command, RetryPolicy, StateSnapshot
from langsmith import tracing_context

from stm32_diagnostic_agent.memory import MemoryAccess
from stm32_diagnostic_agent.context import CONTEXT_TEMPLATE_VERSION
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import BudgetExceeded, LLMError
from stm32_diagnostic_agent.execution import Execution, execution_control, execution_scope
from stm32_diagnostic_agent.workflow.approval import (
    ApprovalBudget, Decision, approval_request, fingerprint, pending_calls, verify_decision, verify_pending,
)
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError, admit_thread, require_closed_thread, thread_config
from stm32_diagnostic_agent.workflow.observability import (
    NODE_NAMES, TokenUsage, TraceRecorder, safe_outcome, upload_langsmith,
)
from stm32_diagnostic_agent.workflow.state import AgentInput, AgentWorkflowState
from stm32_diagnostic_agent.workflow.skills import DEFAULT_SKILL_BYTES, SkillsRun


class RetryableModelError(LLMError):
    """仅由模型节点授权重试的安全异常。"""


def model_retry_policy(settings: ExecutionSettings, max_attempts: int | None = None) -> RetryPolicy:
    """沿用已有退避参数。原生同步退避采用可预判的固定倍率，不启用抖动。"""
    return RetryPolicy(
        max_attempts=1 + settings.max_retries if max_attempts is None else max_attempts,
        initial_interval=settings.retry_base_delay,
        backoff_factor=2, max_interval=settings.retry_max_delay, jitter=False,
        retry_on=RetryableModelError,
    )


@dataclass
class AgentRun:
    """保留每次调用独立的实际计数。节点回滚不会重置该对象。"""

    execution: Execution
    observer: TraceRecorder
    usage: TokenUsage = field(default_factory=TokenUsage)
    model_retry_count: int = 0
    last_retry_kind: str = "other"
    model_call_count: int = 0
    model_node_attempt_count: int = 0
    model_invoke_attempt_count: int = 0
    tool_call_count: int = 0
    skipped_tool_ids: set[str] = field(default_factory=set)
    task_id: str | None = None
    approval_wait_seconds: float = 0
    prior_retries: int = 0
    mcp_tools: list[BaseTool] = field(default_factory=list)
    mcp_manifest: dict | None = None
    skills: SkillsRun | None = None
    memory_access: MemoryAccess | None = None
    memory_reference: dict | None = None
    memory_reference_until: float = 0

    def bind_mcp_tools(self, tools: list[BaseTool]) -> None:
        """保留运行时工具，审批只持久化名称与模型及结果契约的摘要。"""
        self.mcp_tools = tools
        self.mcp_manifest = {
            "names": sorted(tool.name for tool in tools),
            "digest": fingerprint({
                tool.name: [tool.description, tool.args_schema, tool.metadata] for tool in tools
            }),
        }

    def metrics(self) -> dict[str, int | float]:
        """将已统计的真实尝试投影为可序列化字段。"""
        return {
            "model_call_count": self.model_call_count,
            "model_node_attempt_count": self.model_node_attempt_count,
            "model_invoke_attempt_count": self.model_invoke_attempt_count,
            "model_request_attempt_count": self.execution.model_request_attempts,
            "request_attempt_count": self.execution.request_attempts,
            "tool_call_count": self.tool_call_count,
            "retry_count": self.prior_retries + self.model_retry_count + len(self.execution.retries),
            "elapsed_seconds": self.execution.clock() - self.execution.started,
        }

    def approval_budget(self) -> dict:
        """保存任务截至审批点的累计额度与已知用量。"""
        metrics = self.metrics()
        return ApprovalBudget(
            model_calls=self.model_call_count, node_attempts=self.model_node_attempt_count,
            model_attempts=self.model_invoke_attempt_count, model_requests=self.execution.model_request_attempts,
            requests=self.execution.request_attempts, tool_calls=self.tool_call_count,
            retries=metrics["retry_count"], elapsed=metrics["elapsed_seconds"],
            waited=self.approval_wait_seconds, paused_at=self.execution.wall_time(),
            known_usage=self.usage.known, **self.usage.totals,
        ).model_dump()

    def restore(self, budget: ApprovalBudget, state: AgentWorkflowState) -> None:
        """从已耗用时长重建本进程的单调截止时间，并继承计数。"""
        self.execution.started -= budget.elapsed
        self.execution.deadline -= budget.elapsed
        self.execution.model_request_attempts = budget.model_requests
        self.execution.request_attempts = budget.requests
        self.model_call_count = budget.model_calls
        self.model_node_attempt_count = budget.node_attempts
        self.model_invoke_attempt_count = budget.model_attempts
        self.tool_call_count = budget.tool_calls
        self.prior_retries = budget.retries
        self.usage.known = budget.known_usage
        self.usage.totals = {key: getattr(budget, key) for key in self.usage.totals}
        self.usage.seen_ids = {message.id for message in state["messages"] if message.type == "ai" and message.id}
        self.approval_wait_seconds = budget.waited + max(0, self.execution.wall_time() - budget.paused_at)


def try_model_retry(error: LLMError, execution: Execution, attempt: int, policy: RetryPolicy) -> None:
    """将已确认的临时错误交给框架，仅在等待能满足截止时间和服务端要求时允许重试。"""
    remaining = execution.remaining()
    if not error.retryable or policy.max_attempts == 1:
        return
    if attempt < policy.max_attempts:
        delay = min(policy.max_interval, policy.initial_interval * policy.backoff_factor ** (attempt - 1))
        if error.retry_after_seconds > delay:
            return
        if delay >= remaining:
            raise BudgetExceeded("task_timeout") from None
    # 框架可能记录参与重试的异常，始终使用固定消息隔离下游异常正文。
    raise RetryableModelError(
        "临时模型请求失败。", code=error.code, kind=error.kind,
        original_type=error.original_type or type(error).__name__, status_code=error.status_code,
    ) from None


def run_bounded_tool(
    request: ToolCallRequest, execute: Callable[[ToolCallRequest], ToolMessage],
) -> ToolMessage:
    """按每个工具的时间窗口执行，同步超时后丢弃迟到结果并阻止新工具调用。"""
    run: AgentRun = request.runtime.context
    execution = run.execution
    admitted = False
    with run.observer.span("tool", "tool_call", **run.observer.tool_metadata(
        request.tool_call["name"], request.tool_call["id"],
    )) as span:
        try:
            with execution_scope(execution), execution.tool():
                admitted = True
                control = execution.control
                if control is None:
                    run.tool_call_count += 1
                    reply = execute(request)
                else:
                    reply = control.tool(request, execute)
                execution.remaining()
                span.outcome["status"] = "error" if reply.status == "error" else "ok"
                return reply
        except BudgetExceeded:
            if not admitted:
                run.skipped_tool_ids.add(request.tool_call["id"])
            raise


@dataclass(frozen=True)
class AgentWorkflow:
    """编译图的同步入口，为每次 invoke 初始化运行上下文。"""

    graph: CompiledStateGraph
    settings: ExecutionSettings
    clock: Callable[[], float] = time.monotonic
    wall_clock: Callable[[], float] = time.time
    approval_signature: str | None = None
    mcp_scope: Callable[[Execution], AbstractContextManager[list[BaseTool]]] | None = None
    mcp_approval_tools: frozenset[str] = frozenset()
    skills_root: Path | None = None
    skills_max_bytes: int = DEFAULT_SKILL_BYTES

    @property
    def config(self) -> RunnableConfig:
        """返回编译图的默认运行配置。"""
        return self.graph.config

    def get_graph(self, *args, **kwargs):
        """返回 LangGraph 的图结构，保留已有图检查入口。"""
        return self.graph.get_graph(*args, **kwargs)

    def get_state(self, config: RunnableConfig) -> StateSnapshot:
        """读取指定线程的最新原生快照。"""
        if self.graph.checkpointer is None:
            raise CheckpointError("checkpoint_disabled")
        with tracing_context(enabled=False, parent=False):
            return self.graph.get_state(thread_config(config))

    def get_state_history(self, config: RunnableConfig, *, limit: int = 20) -> Iterator[StateSnapshot]:
        """一次读取有限的最近快照，返回从新到旧的迭代器。"""
        if self.graph.checkpointer is None:
            raise CheckpointError("checkpoint_disabled")
        with tracing_context(enabled=False, parent=False):
            return iter(list(self.graph.get_state_history(thread_config(config), limit=limit)))

    def invoke(
        self, task: AgentInput, config: RunnableConfig | None = None, *,
        progress: Callable[[dict], None] | None = None, trace_local: bool = False,
        trace_langsmith: bool = False, trace_directory: Path = Path("logs/traces"),
        memory_access: MemoryAccess | None = None,
    ) -> AgentWorkflowState:
        """执行一张图，仅在需要进度时消费原生 stream。"""
        if self.graph.checkpointer is not None:
            config = thread_config(config)
            query = task.get("query")
            if not isinstance(query, str) or not query.strip():
                raise ValueError("请输入非空的问题文本。")
            admission = admit_thread(config["configurable"]["thread_id"])
        elif "thread_id" in ((config or {}).get("configurable") or {}):
            raise CheckpointError("checkpoint_disabled")
        else:
            admission = nullcontext()
        with admission:
            if self.graph.checkpointer is not None:
                require_closed_thread(self.get_state(config))
            return self._run(task, config, task_id=str(uuid4()) if self.approval_signature else None,
                             progress=progress, trace_local=trace_local, trace_langsmith=trace_langsmith,
                             trace_directory=trace_directory, memory_access=memory_access)

    def resume(
        self, config: RunnableConfig, approval_id: str, decision: Decision, *,
        progress: Callable[[dict], None] | None = None, trace_local: bool = False,
        trace_langsmith: bool = False, trace_directory: Path = Path("logs/traces"),
        memory_access: MemoryAccess | None = None,
    ) -> AgentWorkflowState:
        """校验当前线程的待审批检查点并发送原生 Command，无需原问题。"""
        if not self.approval_signature:
            raise CheckpointError("approval_disabled")
        config = thread_config(config)
        with admit_thread(config["configurable"]["thread_id"]):
            snapshot = self.get_state(config)
            budget = verify_pending(snapshot, self.approval_signature)
            payload = {"approval_id": approval_id, "decision": decision}
            verify_decision(snapshot.values["approval_id"], payload)
            return self._run(Command(resume={snapshot.interrupts[0].id: payload}), config,
                             task_id=snapshot.values["task_id"], previous=snapshot.values, budget=budget,
                             use_mcp=decision == "approve",
                             progress=progress, trace_local=trace_local, trace_langsmith=trace_langsmith,
                             trace_directory=trace_directory, memory_access=memory_access)

    def _run(
        self, task: AgentInput | Command, config: RunnableConfig | None, *, task_id: str | None,
        progress: Callable[[dict], None] | None, trace_local: bool, trace_langsmith: bool, trace_directory: Path,
        previous: AgentWorkflowState | None = None, budget: ApprovalBudget | None = None, use_mcp: bool = True,
        memory_access: MemoryAccess | None = None,
    ) -> AgentWorkflowState:
        """运行一个任务片段，为中断和恢复各自创建独立的追踪对象。"""
        metadata = {"context_template_version": CONTEXT_TEMPLATE_VERSION}
        if self.graph.checkpointer is not None:
            thread_id = config["configurable"]["thread_id"]
            metadata["thread_ref"] = sha256(thread_id.encode("ascii")).hexdigest()[:24]
        if task_id:
            metadata["task_id"] = task_id
        if previous is not None:
            metadata.update(approval_id=previous["approval_id"], previous_trace_id=previous["approval_trace_id"])
        # 同步 custom 等待器占用图线程池；安全事件直接回调，保留单线程执行能力。
        observer = TraceRecorder(self.clock, local=trace_local, cloud=trace_langsmith,
                                 directory=trace_directory, progress=progress)

        def on_retry(event):
            observer.request_retry(event.service, event.attempt, event.kind, event.delay)

        run = AgentRun(Execution(self.settings, clock=self.clock, wall_time=self.wall_clock,
                                 retry_llm=False, on_retry=on_retry), observer, task_id=task_id, memory_access=memory_access)
        control = execution_control.get()
        if control is not None:
            run.execution.control = control
            run.execution.admit_request = control.admit
            run.execution.sleep = control.sleep
            config = {**config, "metadata": {**config.get("metadata", {}), **control.metadata}}
            run.execution.remaining()
            control.admit()
        config = {**(config or {}), "metadata": {
            **(config or {}).get("metadata", {}), "context_template_version": CONTEXT_TEMPLATE_VERSION,
        }}
        if budget is not None:
            run.restore(budget, previous)
        # 自动追踪会捕获原始输入及子调用。云端选项使用下方独立的安全投影。
        with (tracing_context(enabled=False, parent=False), observer.span("task", "agent", **metadata) as span,
              ExitStack() as resources):
            if self.skills_root is not None and use_mcp:
                run.skills = SkillsRun.discover(self.skills_root, self.skills_max_bytes)
                observer.emit(span, "skills_discovery", status=run.skills.status, skill_count=len(run.skills.catalog))
                if previous is not None:
                    try:
                        loads = previous.get("skill_loads", [])
                        run.skills.revalidate(loads, run.execution.remaining)
                        expected = previous.get("approval_skill_targets") or {}
                        current = run.skills.approval_targets(pending_calls(previous), loads)
                        run.skills.changed_calls = {call_id for call_id in expected.keys() | current.keys()
                                                    if call_id not in expected or call_id not in current
                                                    or expected[call_id] != current[call_id]}
                    except BudgetExceeded:
                        # 继续由原审批节点按累计截止时间取消批次。
                        run.execution.deadline = min(run.execution.deadline, run.execution.clock())
                    observer.emit(span, "skills_revalidated", rejected_count=(
                        len(run.skills.blocked) + len(run.skills.stale_resources) + len(run.skills.changed_calls)))
            if self.mcp_scope is not None and use_mcp:
                try:
                    run.bind_mcp_tools(resources.enter_context(self.mcp_scope(run.execution)))
                except BudgetExceeded:
                    if previous is None:
                        raise
                    # 恢复期间耗尽预算，由既有审批节点取消待处理批次。
                    run.execution.deadline = min(run.execution.deadline, run.execution.clock())
                else:
                    if previous is not None and previous.get("approval_mcp_manifest") != run.mcp_manifest:
                        raise CheckpointError("approval_configuration_changed")
                    if not self.mcp_approval_tools <= {tool.name for tool in run.mcp_tools}:
                        raise CheckpointError("invalid_approval_configuration")
            if previous is not None:
                observer.emit(span, "workflow_resumed", notify=False)
                if progress:
                    progress({"event": "workflow_resumed", "trace_id": observer.trace_id, **metadata})
            try:
                if progress is None:
                    result = self.graph.invoke(task, config, context=run)
                else:
                    result = self._stream(task, config, run, progress)
            except GraphRecursionError:
                result = {
                    "query": (previous if previous is not None else task)["query"].strip(), "messages": [],
                    "visited_nodes": [], "tool_trace": [], "sources": [], "status": "failed",
                    "exit_reason": "graph_recursion_limit", "error_code": "graph_recursion_limit",
                    "error_kind": "budget", "error_type": "GraphRecursionError",
                    "result": "触发图递归保护，未完成诊断。",
                }
            if result.get("status") == "pending_approval":
                pending = self.get_state(config)
                if not pending.interrupts:
                    raise CheckpointError("approval_not_pending")
                request = approval_request(pending.values)
                result = {**pending.values, "approval_request": request}
                observer.emit(span, "workflow_interrupted", notify=False, approval_id=request["approval_id"])
                if progress:
                    progress({"event": "workflow_interrupted", "trace_id": observer.trace_id,
                              "status": "pending_approval", "approval_request": request})
            usage = run.usage.summary(max(run.model_invoke_attempt_count, run.execution.model_request_attempts))
            span.outcome.update(safe_outcome(result), **run.metrics(), token_usage=usage)
        delivery = upload_langsmith(observer.events) if trace_langsmith else "disabled"
        return {
            **{key: value for key, value in result.items() if key not in {
                "__interrupt__", "approval_budget", "approval_batch", "approval_policy", "approval_trace_id",
                "approval_mcp_manifest", "approval_skill_targets",
            }}, **run.metrics(), "token_usage": usage,
            **({"task_id": task_id, "approval_wait_seconds": run.approval_wait_seconds} if task_id else {}),
            "trace_id": observer.trace_id, "trace_local_status": observer.local_status,
            "trace_file": str(observer.path) if observer.local_status == "enabled" else None,
            "trace_langsmith_status": delivery,
            **({"skills_status": run.skills.status, "skills_count": len(run.skills.catalog)}
               if run.skills is not None else {}),
        }

    def _stream(self, task: AgentInput | Command, config: RunnableConfig | None, run: AgentRun,
                progress: Callable[[dict], None]) -> AgentWorkflowState:
        """仅从 updates 提取节点名，values 只用于保留最后的状态。"""
        result = None
        trace_id = run.observer.trace_id
        for mode, payload in self.graph.stream(task, config, context=run, stream_mode=["updates", "values"]):
            if mode == "values":
                result = payload
            elif mode == "updates":
                for name in payload:
                    if name in NODE_NAMES:
                        progress({"event": "node_update", "name": name, "trace_id": trace_id})
        assert result is not None
        return result
