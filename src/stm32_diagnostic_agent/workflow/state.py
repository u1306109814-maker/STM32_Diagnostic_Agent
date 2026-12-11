"""定义串行工作流的输入、模拟上下文和节点间状态。"""

from operator import add
from typing import Annotated, Literal, NotRequired, TypedDict

from langgraph.graph import MessagesState

from stm32_diagnostic_agent.agent.loop import ToolTrace
from stm32_diagnostic_agent.rag.citations import Citations
from stm32_diagnostic_agent.rag.context import BuiltContext, SourceReference
from stm32_diagnostic_agent.rag.result_control import RankedChunk
from stm32_diagnostic_agent.workflow.skills import SkillLoadRecord


class DiagnosisContext(TypedDict):
    """记录症状及无真实设备测量的模拟标记，真实检索模式可附参考上下文。"""

    simulated: Literal[True]
    symptom: str
    references: NotRequired[BuiltContext]


class WorkflowState(MessagesState):
    """调用时只需 query。图初始化两个累积列表，其余字段由节点写入。"""

    query: str
    diagnosis_context: NotRequired[DiagnosisContext]
    result: NotRequired[str]
    visited_nodes: Annotated[list[str], add]


class DiagnosisWorkflowState(WorkflowState):
    """诊断图的业务数据，由检索和整理节点写入，输入仍只要求 query。"""

    retrieval_results: NotRequired[list[RankedChunk]]
    retrieval_status: NotRequired[Literal["ok", "empty", "filtered"]]
    rerank_status: NotRequired[Literal["applied", "disabled", "empty", "fallback"]]
    rerank_error_code: NotRequired[str | None]
    sources: NotRequired[Citations]
    status: NotRequired[Literal["answered", "insufficient", "failed"]]


class AgentInput(TypedDict):
    """单次 Agent 任务的公开输入。"""

    query: str


class AgentWorkflowState(MessagesState):
    """图内 Agent 状态。次数由节点覆盖，工具轨迹按批次追加。"""

    query: str
    visited_nodes: Annotated[list[str], add]
    model_call_count: int
    tool_call_count: int
    tool_trace: Annotated[list[ToolTrace], add]
    status: Literal["running", "pending_approval", "rejected", "completed", "insufficient", "budget_exhausted",
                    "timed_out", "failed"]
    exit_reason: str | None
    result: NotRequired[str | None]
    sources: NotRequired[list[SourceReference]]
    model_node_attempt_count: NotRequired[int]
    model_invoke_attempt_count: NotRequired[int]
    model_request_attempt_count: NotRequired[int]
    request_attempt_count: NotRequired[int]
    error_kind: NotRequired[str | None]
    error_type: NotRequired[str | None]
    error_code: NotRequired[str | None]
    http_status: NotRequired[int | None]
    elapsed_seconds: NotRequired[float]
    task_id: NotRequired[str | None]
    approval_id: NotRequired[str | None]
    approval_status: NotRequired[Literal["pending", "approved", "rejected"] | None]
    approval_batch: NotRequired[str | None]
    approval_policy: NotRequired[str | None]
    approval_mcp_manifest: NotRequired[dict | None]
    approval_skill_targets: NotRequired[dict[str, str | None] | None]
    approval_budget: NotRequired[dict | None]
    approval_trace_id: NotRequired[str | None]
    skill_loads: NotRequired[list[SkillLoadRecord]]
    skills_status: NotRequired[str]
    skills_count: NotRequired[int]
