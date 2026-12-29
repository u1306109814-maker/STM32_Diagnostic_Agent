"""进程内 Agent 服务入口。宿主管理会话归属、工作流及保存器生命周期。"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from langchain_core.runnables import RunnableConfig

from stm32_diagnostic_agent.memory import MemoryAccess, MemoryService
from stm32_diagnostic_agent.exceptions import BudgetExceeded, RequestError
from stm32_diagnostic_agent.workflow.approval import Decision, verify_pending
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError, thread_config
from stm32_diagnostic_agent.workflow.observability import NODE_NAMES, safe_outcome
from stm32_diagnostic_agent.workflow.reliability import AgentWorkflow
from stm32_diagnostic_agent.workflow.state import AgentInput, AgentWorkflowState

logger = logging.getLogger(__name__)
EventKind = Literal["node_completed", "resumed", "paused", "finished", "failed"]


class AgentServiceError(ValueError):
    """服务边界错误。异常文本仅包含公开错误码。"""


@dataclass(frozen=True, slots=True)
class ExecutionContext:
    """由可信宿主提供的身份、逻辑任务、会话和执行段关联 ID。"""

    user_id: str
    task_id: str
    thread_id: str
    trace_id: str
    device_id: str | None = None

    def __post_init__(self) -> None:
        """拒绝缺失或非字符串 ID。会话 ID 格式沿用检查点规则。"""
        if any(not isinstance(value, str) or not value.strip()
               for value in (self.user_id, self.task_id, self.thread_id, self.trace_id)):
            raise AgentServiceError("invalid_execution_context")


@dataclass(frozen=True, slots=True)
class ServiceEvent:
    """执行段内的业务进度。sequence 从 1 开始，按同步回调的顺序递增。"""

    kind: EventKind
    sequence: int
    task_id: str
    thread_id: str
    trace_id: str
    node: str | None = None
    status: str | None = None
    reason: str | None = None


@dataclass(frozen=True, slots=True)
class AgentOutput:
    """可公开的执行结果。只保留知识证据标识和审批所需的工具名称。"""

    task_id: str
    thread_id: str
    trace_id: str
    workflow_trace_id: str
    status: str
    exit_reason: str | None
    answer: str | None
    approval_id: str | None
    approval_tools: tuple[str, ...]
    source_chunk_ids: tuple[str, ...]
    model_call_count: int
    tool_call_count: int
    simulated: Literal[True] = True


@dataclass(frozen=True, slots=True)
class SessionStatus:
    """最新会话状态摘要。None 表示该会话还没有检查点。"""

    thread_id: str
    status: str | None
    approval_id: str | None


class AgentService:
    """复用一个带保存器的图。查询会话归属时使用宿主注入的可信解析器。"""

    def __init__(self, workflow: AgentWorkflow, *, owner_of: Callable[[str], str | None], memory_authorizer=None) -> None:
        """接收已编译的图和会话归属查询函数。解析器应可并发调用，归属在会话期间固定。"""
        if not workflow.graph.checkpointer:
            raise AgentServiceError("checkpoint_required")
        self._workflow = workflow
        self._owner_of = owner_of
        self._memory_authorizer = memory_authorizer

    def _authorized_config(self, context: ExecutionContext) -> RunnableConfig:
        """只为允许访问的会话组装内部配置。未知会话与其他用户会话使用同一拒绝码。"""
        config = thread_config({"configurable": {"thread_id": context.thread_id}})
        try:
            owner = self._owner_of(context.thread_id)
        except Exception:
            raise AgentServiceError("session_lookup_failed") from None
        if owner != context.user_id:
            raise AgentServiceError("session_access_denied")
        return config

    def _memory_access(self, context: ExecutionContext):
        self._authorized_config(context)
        if self._memory_authorizer is None:
            raise AgentServiceError("memory_access_denied")

        def authorized(bound):
            self._authorized_config(bound)
            return self._memory_authorizer(bound)

        return MemoryAccess(context, authorized)

    def memory(self, *, context: ExecutionContext) -> MemoryService:
        store = self._workflow.graph.store
        if store is None:
            raise AgentServiceError("memory_disabled")
        access = self._memory_access(context)
        access.require()
        return MemoryService(store, access)

    def invoke(
        self, task: AgentInput, *, context: ExecutionContext,
        progress: Callable[[ServiceEvent], None] | None = None,
    ) -> AgentOutput:
        """提交新一轮问题。输入仅接受既有 AgentInput 字段，策略由组装端决定。"""
        config = self._authorized_config(context)
        if not isinstance(task, dict) or task.keys() != {"query"}:
            raise AgentServiceError("invalid_agent_input")
        query = task["query"]
        if not isinstance(query, str) or not query.strip():
            raise AgentServiceError("invalid_agent_input")
        return self._execute(context, self._workflow.invoke, {"query": query}, config, progress=progress)

    def resume(
        self, approval_id: str, decision: Decision, *, context: ExecutionContext,
        progress: Callable[[ServiceEvent], None] | None = None,
    ) -> AgentOutput:
        """恢复所属会话的待审批任务。审批 ID、决定、预算及工具契约由原工作流校验。"""
        config = self._authorized_config(context)
        return self._execute(context, self._workflow.resume, config, approval_id, decision,
                             progress=progress, use_memory=decision != "reject")

    def get_status(self, *, context: ExecutionContext) -> SessionStatus:
        """读取最新状态，仅在持久化中断通过恢复校验后公开审批 ID。"""
        config = self._authorized_config(context)
        try:
            snapshot = self._workflow.get_state(config)
        except CheckpointError:
            raise
        except Exception:
            raise AgentServiceError("session_status_failed") from None
        status = safe_outcome(snapshot.values)["status"] if "status" in snapshot.values else None
        if status != "pending_approval":
            return SessionStatus(context.thread_id, status, None)
        if snapshot.next == ("human_review",) and not snapshot.interrupts:
            return SessionStatus(context.thread_id, "preparing_approval", None)

        signature = self._workflow.approval_signature
        if signature is not None:
            try:
                verify_pending(snapshot, signature)
            except CheckpointError:
                pass
            else:
                return SessionStatus(context.thread_id, status, snapshot.values["approval_id"])
        return SessionStatus(context.thread_id, "approval_unavailable", None)

    def _execute(
        self, context: ExecutionContext, operation: Callable[..., AgentWorkflowState], *args,
        progress: Callable[[ServiceEvent], None] | None,
        use_memory: bool = True,
    ) -> AgentOutput:
        """执行或恢复一段任务，收敛公开结果及进度。每次调用独立维护事件序号。"""
        sink = progress
        sequence = 0

        def emit(kind: EventKind, *, node: str | None = None,
                 status: str | None = None, reason: str | None = None) -> None:
            """向当前调用推送业务事件。消费失败时关闭本次推送，保留业务执行结果。"""
            nonlocal sequence, sink
            if sink is None:
                return
            sequence += 1
            try:
                sink(ServiceEvent(kind, sequence, context.task_id, context.thread_id,
                                  context.trace_id, node, status, reason))
            except Exception:
                logger.warning("AgentService 进度回调失败，已停止本次事件推送")
                sink = None

        def forward(event: dict) -> None:
            """映射选定的内部事件。暂停及终态由业务结果统一发布。"""
            if event["event"] == "node_update" and event.get("name") in NODE_NAMES:
                emit("node_completed", node=event["name"])
            elif event["event"] == "workflow_resumed":
                emit("resumed")

        try:
            options = {"progress": forward if progress is not None else None}
            if use_memory and self._workflow.graph.store is not None:
                access = self._memory_access(context)
                access.require()
                options["memory_access"] = access
            state = operation(*args, **options)
        except BudgetExceeded as error:
            status = "timed_out" if error.code == "task_timeout" else "budget_exhausted"
            emit("failed", status=status, reason=error.code)
            raise
        except (CheckpointError, RequestError) as error:
            emit("failed", status="failed", reason=error.code)
            raise
        except Exception:
            emit("failed", status="failed", reason="execution_failed")
            raise AgentServiceError("execution_failed") from None

        outcome = safe_outcome(state)
        pending = outcome["status"] == "pending_approval"
        approval = state.get("approval_request", {}) if pending else {}
        result = AgentOutput(
            task_id=context.task_id, thread_id=context.thread_id, trace_id=context.trace_id,
            workflow_trace_id=state["trace_id"], status=outcome["status"],
            exit_reason=outcome.get("exit_reason"), answer=state.get("result"),
            approval_id=approval.get("approval_id"),
            approval_tools=tuple(item["name"] for item in approval.get("tools", ())),
            source_chunk_ids=tuple(source.chunk_id for source in state.get("sources", ())),
            model_call_count=state.get("model_call_count", 0), tool_call_count=state.get("tool_call_count", 0),
        )
        emit("paused" if pending else "finished", status=result.status, reason=result.exit_reason)
        return result
