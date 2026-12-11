"""人工审批的持久化快照、批次绑定与公开审批摘要。"""

import json
from hashlib import sha256
from typing import Literal

from langchain_core.messages import AIMessage
from langchain_core.messages.tool import ToolCall
from langgraph.types import StateSnapshot
from pydantic import BaseModel, ConfigDict, Field

from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError

Decision = Literal["approve", "reject"]
_SAFE_TOOLS = frozenset({"get_device_id", "read_temperature", "read_voltage", "read_fault_code", "search_knowledge",
                        "activate_skill", "read_skill_resource"})


class ApprovalBudget(BaseModel):
    """只保存可验证的累计量，跨进程恢复时不复用单调时间戳。"""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, hide_input_in_errors=True)
    model_calls: int = Field(ge=0)
    node_attempts: int = Field(ge=0)
    model_attempts: int = Field(ge=0)
    model_requests: int = Field(ge=0)
    requests: int = Field(ge=0)
    tool_calls: int = Field(ge=0)
    retries: int = Field(ge=0)
    elapsed: float = Field(ge=0)
    waited: float = Field(ge=0)
    paused_at: float = Field(ge=0)
    known_usage: int = Field(ge=0)
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


def fingerprint(value: object) -> str:
    """使用确定性 JSON 对完整批次或执行配置取摘要。"""
    return sha256(json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def pending_calls(state: dict) -> list[ToolCall]:
    """读取末尾模型消息中的待处理批次。"""
    last = state["messages"][-1]
    return last.tool_calls if isinstance(last, AIMessage) else []


def approval_request(state: dict) -> dict:
    """生成安全的审批请求，参数只显示数量，工具调用 ID 使用审批内摘要。"""
    request_id = state["approval_id"]
    safe_tools = _SAFE_TOOLS.union((state.get("approval_mcp_manifest") or {}).get("names", ()))
    return {
        "approval_id": request_id,
        "task_id": state["task_id"],
        "tools": [{
            "name": call["name"] if call["name"] in safe_tools else "other",
            "tool_call_id": fingerprint([request_id, call["id"]])[:24],
            "arguments": {"parameter_count": len(call["args"])},
        } for call in pending_calls(state)],
    }


def verify_decision(request_id: str, response: object) -> Decision:
    """严格接受具有对应审批 ID 的单个批准或拒绝决定。"""
    if not isinstance(response, dict) or response.keys() != {"approval_id", "decision"}:
        raise CheckpointError("invalid_approval_decision")
    if not isinstance(response["approval_id"], str) or response["approval_id"] != request_id:
        raise CheckpointError("approval_id_mismatch")
    if not isinstance(response["decision"], str) or response["decision"] not in ("approve", "reject"):
        raise CheckpointError("invalid_approval_decision")
    return response["decision"]


def verify_pending(snapshot: StateSnapshot, signature: str) -> ApprovalBudget:
    """核对最新中断、实际批次、运行配置及已耗用额度后才允许恢复。"""
    state = snapshot.values
    if state.get("status") != "pending_approval" or snapshot.next != ("human_review",) or len(snapshot.interrupts) != 1:
        raise CheckpointError("approval_not_pending")
    if state.get("approval_policy") != signature:
        raise CheckpointError("approval_configuration_changed")
    try:
        calls = pending_calls(state)
        if (not calls or fingerprint(calls) != state["approval_batch"]
                or snapshot.interrupts[0].value != approval_request(state)):
            raise CheckpointError("approval_batch_changed")
        budget = ApprovalBudget.model_validate(state["approval_budget"])
    except CheckpointError:
        raise
    except (KeyError, IndexError, TypeError, ValueError):
        raise CheckpointError("invalid_approval_checkpoint") from None
    if (not 0 < budget.model_calls <= budget.model_attempts <= budget.node_attempts
            or budget.model_requests > budget.requests or budget.known_usage > budget.model_attempts
            or budget.model_calls != state.get("model_call_count") or budget.tool_calls != state.get("tool_call_count")):
        raise CheckpointError("invalid_approval_checkpoint")
    return budget
