"""使用阶段一工具与 LangGraph ToolNode 执行有次数上限的诊断任务。"""

import json
import time
from collections.abc import Callable
from dataclasses import asdict
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Literal
from uuid import uuid4

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.store.base import BaseStore
from stm32_diagnostic_agent.memory import MemoryService
from stm32_diagnostic_agent.context import ContextBuilder, MEMORY_TEMPLATE, relevant_history, safe_preference
from langgraph.errors import NodeError, NodeTimeoutError
from langgraph.graph import END, START, StateGraph
from langgraph.prebuilt import ToolNode, tools_condition
from langgraph.prebuilt.tool_node import ToolInvocationError
from langgraph.runtime import Runtime
from langgraph.types import Command, Overwrite, RetryPolicy, interrupt

from stm32_diagnostic_agent.agent.loop import DEFAULT_SYSTEM_MESSAGE, ToolTrace
from stm32_diagnostic_agent.agent.report_evidence import collect_report_evidence
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ConfigurationError, ErrorKind, LLMError, RequestError
from stm32_diagnostic_agent.execution import execution_scope
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.prompt import INSUFFICIENT_PREFIX
from stm32_diagnostic_agent.rag.vector_store import VectorStoreError
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow.approval import approval_request, fingerprint, pending_calls, verify_decision
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError
from stm32_diagnostic_agent.workflow.nodes import validate_input
from stm32_diagnostic_agent.workflow.observability import safe_kind, safe_outcome
from stm32_diagnostic_agent.workflow.reliability import (
    AgentRun, AgentWorkflow, RetryableModelError, model_retry_policy, run_bounded_tool, try_model_retry,
)
from stm32_diagnostic_agent.workflow.state import AgentInput, AgentWorkflowState
from stm32_diagnostic_agent.workflow.skills import (
    DEFAULT_SKILL_BYTES, SKILL_ERRORS, SKILL_TOOL_NAMES, SKILL_TOOLS, SkillToolError,
    commit_skill_reply, model_skill_messages,
)

if TYPE_CHECKING:
    from stm32_diagnostic_agent.mcp_client import HTTPConfig, StdioConfig

_SYSTEM_MESSAGE = (
    DEFAULT_SYSTEM_MESSAGE + "如缺少诊断依据，请以“参考资料不足”开头。"
    "先使用工具取得任务所需的数据。引用工具证据时使用其原始信息，文件来源由程序从工具回执整理。"
    "区分先前对话中的历史资料与本轮获取的证据；不要把历史工具结果说成本轮新读数或新检索结果。"
)
_TRANSIENT = {ErrorKind.NETWORK, ErrorKind.TIMEOUT, ErrorKind.RATE_LIMIT, ErrorKind.SERVER}
_UNAVAILABLE = ("not_found", "empty", "filtered")
_MCP_ERRORS = {
    "mcp_connection", "mcp_protocol", "mcp_tool_error", "mcp_invalid_result",
    "mcp_unsupported_content", "mcp_result_too_large",
}
_TOOL_ERRORS = {
    "unknown_tool", "invalid_arguments", "task_timeout", "tool_timeout", "tool_failed", "storage",
    *ErrorKind, *_MCP_ERRORS, *SKILL_ERRORS,
}


def _initialize(state: AgentWorkflowState, runtime: Runtime[AgentRun]) -> dict[str, object]:
    """只追加新问题，覆盖上一轮的任务字段和两个累积通道。"""
    update = validate_input(state)
    messages = update["messages"] if state["messages"] else [SystemMessage(content=_SYSTEM_MESSAGE), *update["messages"]]
    return {
        **update, "messages": messages, "visited_nodes": Overwrite(update["visited_nodes"]),
        "tool_trace": Overwrite([]), "sources": [], "result": None,
        "model_call_count": 0, "tool_call_count": 0, "status": "running", "exit_reason": None,
        "model_node_attempt_count": 0, "model_invoke_attempt_count": 0, "model_request_attempt_count": 0,
        "request_attempt_count": 0, "elapsed_seconds": 0.0,
        "error_kind": None, "error_type": None, "error_code": None, "http_status": None,
        "task_id": runtime.context.task_id, "approval_id": None, "approval_status": None,
        "approval_policy": None, "approval_batch": None, "approval_budget": None, "approval_trace_id": None,
        **({"approval_mcp_manifest": None} if "approval_mcp_manifest" in state else {}),
        **({"approval_skill_targets": None} if "approval_skill_targets" in state else {}),
        **({"skill_loads": []} if runtime.context.skills is not None or "skill_loads" in state else {}),
    }


def _observe_node(name: str, node, *, takes_runtime: bool = True, takes_config: bool = False):
    """为节点尝试添加 span，节点仍提交原有的局部更新。"""
    def invoke(state: AgentWorkflowState, config: RunnableConfig, runtime: Runtime[AgentRun]):
        run = runtime.context
        with run.observer.span("node", name, attempt=runtime.execution_info.node_attempt) as span:
            kwargs = {"runtime": runtime} if takes_runtime else {}
            if takes_config:
                kwargs["config"] = config
            update = node(state, **kwargs)
            span.outcome.update(safe_outcome(update))
            return update

    return invoke


def _budget_reason(state: AgentWorkflowState, max_rounds: int, max_tool_calls: int) -> str | None:
    """预留一次后续模型调用，并确认整批工具请求有足够额度。"""
    if state["model_call_count"] >= max_rounds:
        return "max_rounds"
    if state["tool_call_count"] + len(pending_calls(state)) > max_tool_calls:
        return "max_tool_calls"
    return None


def _valid_association(state: AgentWorkflowState, response: AIMessage) -> bool:
    """检查调用关联及批次 JSON，防止非法请求进入审批、工具或检查点。"""
    if response.invalid_tool_calls or any(not call["name"].strip() for call in response.tool_calls):
        return False
    if response.tool_calls:
        try:
            json.dumps(response.tool_calls, allow_nan=False, sort_keys=True)
        except (TypeError, ValueError, RecursionError):
            return False
    ids = [call.get("id") for call in response.tool_calls]
    if any(not isinstance(value, str) or not value.strip() for value in ids):
        return False
    if len(ids) != len(set(ids)):
        return False
    previous_ids = {message.tool_call_id for message in state["messages"] if isinstance(message, ToolMessage)}
    return not previous_ids.intersection(ids) and (
        response.id is None or all(response.id != message.id for message in state["messages"])
    )


def _call_model(
    state: AgentWorkflowState, runtime: Runtime[AgentRun], *,
    llm: LLMClient | None, tools: list[BaseTool], policy: RetryPolicy,
) -> dict[str, object]:
    """在运行上下文统计尝试，仅在节点成功时提交模型消息。"""
    if llm is None:
        raise ConfigurationError("查询检查点的图只支持读取状态。")
    run = runtime.context
    run.model_node_attempt_count += 1
    attempt = runtime.execution_info.node_attempt
    observer = run.observer
    if attempt > 1:
        run.model_retry_count += 1
        observer.emit(observer.current.get(), "retry", layer="node", attempt=attempt,
                      error_kind=run.last_retry_kind)
    run.execution.remaining()
    if attempt == 1:
        run.model_call_count += 1
    run.model_invoke_attempt_count += 1
    with observer.span("model", "llm_invoke", model_call=run.model_call_count, attempt=attempt):
        try:
            with execution_scope(run.execution):
                if run.execution.control is not None:
                    run.execution.control.admit()
                bound = tools
                if run.skills is not None and not run.skills.catalog:
                    bound = [tool for tool in tools if tool.name not in SKILL_TOOL_NAMES]
                # Refresh trusted rules for checkpoint resumes; the historical state stays intact.
                original = state["messages"]
                current = original
                if original and isinstance(original[0], SystemMessage):
                    current = [original[0].model_copy(update={"content": _SYSTEM_MESSAGE}), *original[1:]]
                messages = model_skill_messages({**state, "messages": current}, run.skills)
                if runtime.store is not None and run.memory_access is not None:
                    run.memory_access.require()
                    now = run.execution.clock()
                    if run.memory_reference is None or now >= run.memory_reference_until:
                        run.memory_reference = MemoryService(runtime.store, run.memory_access).references()
                        run.memory_reference_until = now + 30
                    reference = dict(run.memory_reference)
                    question = next((message.text for message in reversed(state["messages"])
                                     if isinstance(message, HumanMessage)), "")
                    reference["history"] = relevant_history(question, reference["history"])
                    reference["report_language"] = safe_preference(reference["report_language"])
                    if reference["report_language"] or reference["history"]:
                        # This transient input is never a tool result or a checkpoint update.
                        messages = [*messages[:1], SystemMessage(content=MEMORY_TEMPLATE.render(
                            {"scope": "仅参考当前任务授权范围内的信息。"}
                        )), HumanMessage(content=json.dumps(reference, ensure_ascii=False), name="memory_reference"),
                                    *messages[1:]]
                definitions = [*bound, *run.mcp_tools] if run.mcp_tools else bound
                if not isinstance(llm, LLMClient):
                    messages = list(ContextBuilder().build(messages, tools=definitions).messages)
                response = llm.invoke(messages, tools=definitions)
        except LLMError as error:
            run.last_retry_kind = safe_kind(error.kind)
            try_model_retry(error, run.execution, attempt, policy)
            raise
        run.usage.record(response)
    run.execution.remaining()
    update = {"model_call_count": run.model_call_count, "visited_nodes": ["call_model"]}
    if not _valid_association(state, response):
        reason = "invalid_tool_association"
    elif response.response_metadata.get("finish_reason") in ("length", "content_filter"):
        reason = "incomplete_answer"
    elif not response.tool_calls and not response.text.strip():
        reason = "empty_answer"
    else:
        return {**update, "messages": [response]}
    return {**update, "status": "failed", "exit_reason": reason, "error_kind": "model_response",
            "error_code": reason, "error_type": "AIMessage"}


def _route_after_model(
    state: AgentWorkflowState, *, max_rounds: int, max_tool_calls: int, approval_tools: frozenset[str],
) -> Literal["tools", "budget_exhausted", "prepare_approval", "finalize"]:
    """在有效的工具请求上检查预算，其余路径交给结果节点。"""
    if state["status"] == "failed" or tools_condition(state) != "tools":
        return "finalize"
    if _budget_reason(state, max_rounds, max_tool_calls):
        return "budget_exhausted"
    if any(call["name"] in approval_tools for call in pending_calls(state)):
        return "prepare_approval"
    return "tools"


def _error_body(code: str, *, fatal: bool = False) -> str:
    """生成供模型处理的错误回执，只包含受控分类。"""
    return json.dumps({"status": "error", "code": code, "fatal": fatal}, ensure_ascii=False)


def _handle_tool_error(error: Exception) -> str:
    """替换 ToolNode 默认异常正文，并标记会终止工作流的错误。"""
    if isinstance(error, ToolInvocationError):
        return _error_body("invalid_arguments")
    if isinstance(error, SkillToolError):
        return _error_body(error.code)
    if isinstance(error, BudgetExceeded):
        return _error_body(error.code, fatal=error.code == "task_timeout")
    if isinstance(error, TimeoutError):
        return _error_body("tool_timeout")
    if isinstance(error, ConfigurationError):
        return _error_body("configuration", fatal=True)
    if isinstance(error, VectorStoreError):
        return _error_body("storage", fatal=True)
    if isinstance(error, RequestError):
        if error.code in _MCP_ERRORS:
            return _error_body(error.code, fatal=error.code not in {"mcp_connection", "mcp_tool_error"})
        return _error_body(error.kind.value, fatal=error.kind not in _TRANSIENT)
    return _error_body("tool_failed", fatal=True)


def _closed_batch(
    state: AgentWorkflowState, names: frozenset[str], code: str,
) -> tuple[list[ToolMessage], list[ToolTrace]]:
    """为未执行或未能关联的整批请求生成错误回执。"""
    messages, traces = [], []
    for call in pending_calls(state):
        name = call["name"]
        messages.append(ToolMessage(
            content=_error_body(code), name=name, tool_call_id=call["id"], status="error",
        ))
        traces.append(ToolTrace(
            state["model_call_count"], name if name in names else "<未注册>", call["id"], {},
            "error" if code == "tool_protocol" else "skipped", code,
        ))
    return messages, traces


def _tool_body(message: ToolMessage) -> dict:
    """提取项目工具的 JSON 状态，文本回执仍作为原始消息保留。"""
    try:
        data = json.loads(message.content)
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _execute_tools(
    state: AgentWorkflowState, config: RunnableConfig, runtime: Runtime[AgentRun], *,
    node: ToolNode, names: frozenset[str], approval_tools: frozenset[str],
) -> dict[str, object]:
    """将已获准的整批请求提交给 ToolNode，记录真实回执及摘要。"""
    calls = pending_calls(state)
    if any(call["name"] in approval_tools for call in calls) and (
        state.get("approval_status") != "approved" or fingerprint(calls) != state.get("approval_batch")
    ):
        raise CheckpointError("approval_batch_changed")
    run = runtime.context
    run.execution.remaining()
    if run.mcp_tools:
        node = ToolNode([*node.tools_by_name.values(), *run.mcp_tools],
                        handle_tool_errors=_handle_tool_error, wrap_tool_call=run_bounded_tool)
        names = names.union(tool.name for tool in run.mcp_tools)
    output = node.invoke(state, config={**config, "max_concurrency": 1})
    update: dict[str, object] = {"visited_nodes": ["tools"], "tool_call_count": run.tool_call_count}
    replies = output["messages"] if isinstance(output, dict) else []
    if (not all(isinstance(reply, ToolMessage) for reply in replies)
            or [(reply.name, reply.tool_call_id) for reply in replies]
            != [(call["name"], call["id"]) for call in calls]):
        messages, traces = _closed_batch(state, names, "tool_protocol")
        return {**update, "status": "failed", "exit_reason": "tool_protocol",
                "messages": messages, "tool_trace": traces}

    messages, traces = [], []
    skill_loads = list(state.get("skill_loads", []))
    fatal = None
    task_expired = False
    for reply in replies:
        name = reply.name
        if name not in names:
            # ToolNode 的未知工具分支绕过异常处理器，替换其默认正文。
            reply = reply.model_copy(update={"content": _error_body("unknown_tool")})
        if run.skills is not None and name in SKILL_TOOL_NAMES and reply.status == "success":
            reply, deduplicated = commit_skill_reply(reply, state, skill_loads, messages, run.skills)
            run.observer.emit(run.observer.current.get(), "skill_load",
                              status="already_loaded" if deduplicated else "ok" if reply.status == "success" else "error",
                              **run.observer.tool_metadata(name, reply.tool_call_id))
        body = _tool_body(reply)
        code = None
        if reply.status == "error":
            reported = body.get("code")
            code = reported if isinstance(reported, str) and reported in _TOOL_ERRORS else "tool_failed"
            if code == "tool_failed" or body.get("fatal") is True:
                fatal = fatal or code
            task_expired |= code == "task_timeout"
            run.observer.emit(run.observer.current.get(), "tool_error", error_kind=safe_kind(code),
                              **run.observer.tool_metadata(name, reply.tool_call_id))
        elif body.get("status") in _UNAVAILABLE:
            code = body["status"]
        messages.append(reply)
        status = "skipped" if reply.tool_call_id in run.skipped_tool_ids else ("error" if code else "ok")
        traces.append(ToolTrace(
            state["model_call_count"], name if name in names else "<未注册>", reply.tool_call_id, {},
            status, code,
        ))

    if task_expired:
        update.update(status="timed_out", exit_reason="task_timeout", error_code="task_timeout",
                      error_kind="budget", error_type="BudgetExceeded")
    elif fatal:
        update.update(status="failed", exit_reason=f"tool:{fatal}", error_code=fatal,
                      error_kind=fatal if fatal in ErrorKind else "tool_execution")
    if run.skills is not None:
        update["skill_loads"] = skill_loads
    return {**update, "messages": messages, "tool_trace": traces}


def _route_after_tools(
    state: AgentWorkflowState, *, max_rounds: int,
) -> Literal["call_model", "budget_exhausted", "finalize"]:
    """工具执行后再次检查安全退出和剩余模型调用额度。"""
    if state["status"] != "running":
        return "finalize"
    return "budget_exhausted" if state["model_call_count"] >= max_rounds else "call_model"


def _budget_exhausted(
    state: AgentWorkflowState, runtime: Runtime[AgentRun], *,
    max_rounds: int, max_tool_calls: int, names: frozenset[str],
) -> dict[str, object]:
    """关闭未执行的批次并保留明确超限状态。"""
    reason = _budget_reason(state, max_rounds, max_tool_calls)
    assert reason is not None
    messages, traces = _closed_batch(state, names.union(tool.name for tool in runtime.context.mcp_tools), reason)
    return {
        "messages": messages, "tool_trace": traces, "visited_nodes": ["budget_exhausted"],
        "status": "budget_exhausted", "exit_reason": reason, "result": "执行预算不足，任务未完成。",
    }


def _prepare_approval(
    state: AgentWorkflowState, runtime: Runtime[AgentRun], *, signature: str,
) -> dict[str, object]:
    """在独立提交步保存批次和预算，让 human_review 可以安全重跑。"""
    run = runtime.context
    request_id = str(uuid4())
    calls = pending_calls(state)
    targets = run.skills.approval_targets(calls, state.get("skill_loads", [])) if run.skills is not None else None
    run.observer.emit(run.observer.current.get(), "approval_requested", approval_id=request_id)
    return {
        "status": "pending_approval", "approval_status": "pending", "approval_id": request_id,
        "approval_batch": fingerprint(calls), "approval_policy": signature,
        "approval_budget": run.approval_budget(), "approval_trace_id": run.observer.trace_id,
        **({"approval_mcp_manifest": run.mcp_manifest} if run.mcp_manifest is not None else {}),
        **({"approval_skill_targets": targets} if targets is not None else {}),
        "visited_nodes": ["prepare_approval"],
    }


def _human_review(
    state: AgentWorkflowState, runtime: Runtime[AgentRun], *, max_rounds: int, max_tool_calls: int,
) -> Command[Literal["tools", "cancel_tools"]]:
    """先暂停，恢复后核对决定、批次和剩余预算，再选择唯一出口。"""
    response = interrupt(approval_request(state))
    decision = verify_decision(state["approval_id"], response)
    if fingerprint(pending_calls(state)) != state["approval_batch"]:
        raise CheckpointError("approval_batch_changed")
    run = runtime.context
    observer = run.observer
    update = {"visited_nodes": ["human_review"], "approval_status": "approved" if decision == "approve" else "rejected",
              "approval_budget": None}
    observer.emit(observer.current.get(), f"approval_{update['approval_status']}", approval_id=state["approval_id"])
    if decision == "reject":
        return Command(update={**update, "status": "rejected", "exit_reason": "human_rejected"}, goto="cancel_tools")
    try:
        run.execution.remaining()
    except BudgetExceeded as error:
        return Command(update={**update, "status": "timed_out", "exit_reason": error.code}, goto="cancel_tools")
    reason = _budget_reason(state, max_rounds, max_tool_calls)
    if reason:
        return Command(update={**update, "status": "budget_exhausted", "exit_reason": reason}, goto="cancel_tools")
    skills = run.skills
    if (skills is not None and (skills.blocked or skills.stale_resources or skills.changed_calls)
            and any(call["name"] not in SKILL_TOOL_NAMES for call in pending_calls(state))):
        observer.emit(observer.current.get(), "approval_skill_context_changed", status="rejected")
        return Command(update={**update, "approval_status": "rejected", "status": "rejected",
                               "exit_reason": "skill_approval_changed"}, goto="cancel_tools")
    return Command(update={**update, "status": "running"}, goto="tools")


def _cancel_tools(state: AgentWorkflowState, *, names: frozenset[str]) -> dict[str, object]:
    """按每个原始调用 ID 写入取消回执，不运行工具或模型。"""
    status = state["status"]
    approved_names = (state.get("approval_mcp_manifest") or {}).get("names", [])
    messages, traces = _closed_batch(state, names.union(approved_names), state["exit_reason"])
    result = {
        "rejected": "人工拒绝了工具调用，诊断已结束。",
        "timed_out": "执行时间预算不足，未执行待审批工具。",
        "budget_exhausted": "执行次数预算不足，未执行待审批工具。",
    }[status]
    if state["exit_reason"] == "skill_approval_changed":
        result = "审批等待期间技能依据已变化，待执行批次已取消。请重新发起诊断。"
    return {"messages": messages, "tool_trace": traces, "visited_nodes": ["cancel_tools"], "result": result}


def _handle_node_error(
    state: AgentWorkflowState, error: NodeError, runtime: Runtime[AgentRun], *, names: frozenset[str],
) -> Command[Literal["finalize"]]:
    """用框架提供的失败上下文结束任务，仅提交分类和合法回执。"""
    failure = error.error
    status = "failed"
    reason, code, kind = "internal_error", "internal_error", "other"
    original = type(failure).__name__
    details = {}
    if isinstance(failure, BudgetExceeded):
        status, reason, code, kind = "timed_out", failure.code, failure.code, "budget"
    elif isinstance(failure, NodeTimeoutError):
        status, reason, code, kind = "timed_out", "node_timeout", "node_timeout", "timeout"
    elif isinstance(failure, ConfigurationError):
        reason, code, kind = "configuration", "configuration", "configuration"
    elif isinstance(failure, LLMError):
        code, kind = failure.code, failure.kind.value
        reason = "retry_exhausted" if isinstance(failure, RetryableModelError) else f"llm:{code}"
        original = failure.original_type or original
        if failure.status_code is not None:
            details["http_status"] = failure.status_code
    if error.node == "tools":
        names = names.union(tool.name for tool in runtime.context.mcp_tools)
        messages, traces = _closed_batch(state, names, code)
        details.update(messages=messages, tool_trace=traces)
    with runtime.context.observer.span("node", "error_handler", failed_node=error.node) as span:
        span.outcome.update(safe_outcome({"status": status, "exit_reason": reason, "error_kind": kind}))
    return Command(goto="finalize", update={
        **details, **runtime.context.metrics(), "visited_nodes": [error.node],
        "status": status, "exit_reason": reason, "error_code": code, "error_kind": kind, "error_type": original,
    })


def _finalize(state: AgentWorkflowState, runtime: Runtime[AgentRun]) -> dict[str, object]:
    """恢复已关联的真实知识来源，并保留模型成功、部分完成和异常的区别。"""
    messages = state["messages"]
    # 历史证据仍在各自的工具回执中，本轮来源只从最近一个用户问题之后取值。
    start = next(i for i in range(len(messages) - 1, -1, -1) if isinstance(messages[i], HumanMessage))
    evidence = collect_report_evidence(messages[start:])
    update = {**runtime.context.metrics(), "visited_nodes": ["finalize"], "sources": list(evidence.sources.values())}
    if state["status"] in ("budget_exhausted", "rejected"):
        return update
    if state["status"] == "failed":
        return {**update, "result": "执行失败，未完成诊断。"}
    if state["status"] == "timed_out":
        return {**update, "result": "执行时间预算不足，未完成诊断。"}
    try:
        runtime.context.execution.remaining()
    except BudgetExceeded as error:
        return {**update, "status": "timed_out", "exit_reason": error.code, "error_code": error.code,
                "error_kind": "budget", "error_type": "BudgetExceeded", "result": "执行时间预算不足，未完成诊断。"}

    unresolved: dict[str, int] = {}
    for item in state["tool_trace"]:
        if item.status == "error":
            unresolved[item.name] = item.round_number
        elif item.round_number > unresolved.get(item.name, item.round_number):
            del unresolved[item.name]
    answer = state["messages"][-1].text.strip()
    if answer.startswith(INSUFFICIENT_PREFIX):
        return {**update, "status": "insufficient", "exit_reason": "insufficient_evidence", "result": answer}
    if unresolved or evidence.issues and not evidence.sources and not evidence.observations:
        return {**update, "status": "insufficient", "exit_reason": "unresolved_tools",
                "result": f"{INSUFFICIENT_PREFIX}：存在未恢复的工具结果，无法完成诊断。"}
    return {**update, "status": "completed", "exit_reason": "completed", "result": answer}


def build_agent_workflow(
    llm: LLMClient | None, registry: ToolRegistry, *, max_rounds: int = 8, max_tool_calls: int = 16,
    execution_settings: ExecutionSettings | None = None, max_attempts: int | None = None,
    clock: Callable[[], float] = time.monotonic,
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
    approval_tools: frozenset[str] = frozenset(),
    wall_clock: Callable[[], float] = time.time,
    mcp_config: "StdioConfig | HTTPConfig | None" = None,
    skills_enabled: bool = False,
    skills_root: str | Path = Path(".agents/skills"),
    skills_max_bytes: int = DEFAULT_SKILL_BYTES,
) -> AgentWorkflow:
    """按阶段一默认额度绑定同一份白名单，编译同步 Agent Loop。"""
    if type(max_rounds) is not int or max_rounds < 1:
        raise ValueError("最大模型轮数必须为正整数")
    if type(max_tool_calls) is not int or max_tool_calls < 0:
        raise ValueError("最大工具调用次数必须为非负整数")
    if max_attempts is not None and (type(max_attempts) is not int or not 1 <= max_attempts <= 11):
        raise ValueError("模型节点总尝试次数必须为 1 至 11 的整数")
    tools = registry.list_tools()
    skill_root = Path(skills_root) if skills_enabled else None
    if skill_root is not None:
        if type(skills_max_bytes) is not int or skills_max_bytes <= 0:
            raise ConfigurationError("技能累计载荷上限必须为正整数字节数。")
        if any(registry.contains(name) for name in SKILL_TOOL_NAMES):
            raise ConfigurationError("技能工具名与现有工具注册冲突。")
        tools = [*tools, *SKILL_TOOLS]
    names = frozenset(tool.name for tool in tools)
    if approval_tools and (checkpointer is None or mcp_config is None and not approval_tools <= names):
        raise CheckpointError("invalid_approval_configuration")
    open_runtime_tools = None
    mcp_policy = {}
    if mcp_config is not None:
        from stm32_diagnostic_agent.agent.mcp import open_mcp_tools

        options = asdict(mcp_config)
        if options.get("cwd") is not None:
            options["cwd"] = str(options["cwd"])
        mcp_policy = {"mcp": options}

        def open_runtime_tools(execution):
            """用独立注册表发现本次工具，避免跨线程或审批片段共享对象。"""
            temporary = ToolRegistry()
            for tool in tools:
                temporary.register(tool)
            return open_mcp_tools(temporary, mcp_config, execution)
    settings = execution_settings or ExecutionSettings()
    policy = model_retry_policy(settings, max_attempts)
    signature = fingerprint({
        "approval_tools": sorted(approval_tools), "registered_tools": sorted(names), "settings": settings.model_dump(),
        "max_rounds": max_rounds, "max_tool_calls": max_tool_calls, "max_attempts": policy.max_attempts,
        **mcp_policy, **({"skills_root": str(skill_root), "skills_max_bytes": skills_max_bytes}
                         if skill_root is not None else {}),
    }) if approval_tools else None
    # 查询入口也要认识审批节点，才能由 LangGraph 还原原生挂起任务。
    inspection = checkpointer is not None and llm is None and not names
    handler = partial(_handle_node_error, names=names)
    tool_node = ToolNode(tools, handle_tool_errors=_handle_tool_error, wrap_tool_call=run_bounded_tool)
    graph = StateGraph(AgentWorkflowState, input_schema=AgentInput, context_schema=AgentRun)
    graph.add_node("validate_input", _observe_node("validate_input", _initialize))
    graph.add_node("call_model", _observe_node("call_model", partial(_call_model, llm=llm, tools=tools, policy=policy)),
                   retry_policy=policy, error_handler=handler)
    graph.add_node("tools", _observe_node("tools", partial(_execute_tools, node=tool_node, names=names,
                                                           approval_tools=approval_tools),
                                         takes_config=True), error_handler=handler)
    graph.add_node("budget_exhausted", _observe_node("budget_exhausted", partial(
        _budget_exhausted, max_rounds=max_rounds, max_tool_calls=max_tool_calls, names=names,
    )))
    graph.add_node("finalize", _observe_node("finalize", _finalize))
    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "call_model")
    routes = {"tools": "tools", "budget_exhausted": "budget_exhausted", "finalize": "finalize"}
    if signature or inspection:
        graph.add_node("prepare_approval", _observe_node("prepare_approval", partial(
            _prepare_approval, signature=signature or "",
        )))
        graph.add_node("human_review", partial(_human_review, max_rounds=max_rounds, max_tool_calls=max_tool_calls),
                       destinations=("tools", "cancel_tools"))
        graph.add_node("cancel_tools", _observe_node("cancel_tools", partial(_cancel_tools, names=names),
                                                     takes_runtime=False))
        graph.add_edge("prepare_approval", "human_review")
        graph.add_edge("cancel_tools", "finalize")
        routes["prepare_approval"] = "prepare_approval"
    graph.add_conditional_edges("call_model", partial(
        _route_after_model, max_rounds=max_rounds, max_tool_calls=max_tool_calls, approval_tools=approval_tools,
    ), routes)
    graph.add_conditional_edges("tools", partial(
        _route_after_tools, max_rounds=max_rounds,
    ), {"call_model": "call_model", "budget_exhausted": "budget_exhausted", "finalize": "finalize"})
    graph.add_edge("budget_exhausted", "finalize")
    graph.add_edge("finalize", END)
    return AgentWorkflow(
        graph.compile(checkpointer=checkpointer, store=store).with_config(recursion_limit=4 * max_rounds + 4 if signature
                                                            else 2 * max_rounds + 4),
        settings, clock, wall_clock, signature, open_runtime_tools, approval_tools - names, skill_root, skills_max_bytes,
    )
