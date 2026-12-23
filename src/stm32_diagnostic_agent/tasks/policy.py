"""Deterministic role, device, and tool authorization policy."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from stm32_diagnostic_agent.tools.devices import DeviceIdInput, DeviceNameInput, load_devices
from stm32_diagnostic_agent.tools.knowledge import KnowledgeInput

Role = Literal["viewer", "engineer", "approver", "admin"]
ToolCategory = Literal[
    "local_device_lookup",
    "local_device_read",
    "mcp_device_read",
    "public_knowledge",
    "skill",
    "test_write",
]

VALID_ROLES: frozenset[str] = frozenset({"viewer", "engineer", "approver", "admin"})
ROLE_CAPABILITIES: dict[str, frozenset[str]] = {
    "viewer": frozenset({"diagnose_read"}),
    "engineer": frozenset({"diagnose_read", "diagnose_write"}),
    "approver": frozenset({"diagnose_read", "approve"}),
    "admin": frozenset({"manage_permissions"}),
}

DEVICE_ID_RE = re.compile(r"^SIM-[0-9]{3}$")

LOCAL_DEVICE_READ_TOOLS = frozenset({"read_temperature", "read_voltage", "read_fault_code"})
LOCAL_DEVICE_LOOKUP_TOOLS = frozenset({"get_device_id"})
MCP_DEVICE_READ_TOOLS = frozenset({
    "mcp_device__get_device_status",
    "mcp_device__read_voltage",
    "mcp_device__read_temperature",
    "mcp_device__get_fault_code",
})
PUBLIC_KNOWLEDGE_TOOLS = frozenset({"search_knowledge"})
SKILL_TOOLS = frozenset({"activate_skill", "read_skill_resource"})


class _ActivateSkillInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=128)


class _ReadSkillResourceInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(min_length=1, max_length=128)
    relative_path: str = Field(min_length=1, max_length=256)


class _TestWriteInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    device_id: str = Field(pattern=r"^SIM-[0-9]{3}$")
    value: Any = None
    action: str | None = None


@dataclass(frozen=True, slots=True)
class ToolDecision:
    """Result of deterministic pre-execution authorization."""

    allowed: bool
    category: ToolCategory | None
    device_id: str | None = None
    code: str | None = None
    required_permission: Literal["read", "write"] | None = None


def is_valid_device_id(device_id: object) -> bool:
    return isinstance(device_id, str) and DEVICE_ID_RE.fullmatch(device_id) is not None


def role_allows(role: str, capability: str) -> bool:
    return role in ROLE_CAPABILITIES and capability in ROLE_CAPABILITIES[role]


def classify_tool(name: str, *, test_write_tools: frozenset[str] = frozenset()) -> ToolCategory | None:
    """Explicitly classify a tool; unknown tools return None (deny by default)."""
    if name in LOCAL_DEVICE_LOOKUP_TOOLS:
        return "local_device_lookup"
    if name in LOCAL_DEVICE_READ_TOOLS:
        return "local_device_read"
    if name in MCP_DEVICE_READ_TOOLS:
        return "mcp_device_read"
    if name in PUBLIC_KNOWLEDGE_TOOLS:
        return "public_knowledge"
    if name in SKILL_TOOLS:
        return "skill"
    if name in test_write_tools:
        return "test_write"
    return None


def resolve_device_name(device_name: str, device_path: str | Path = "data/mock/devices.json") -> str | None:
    """Resolve a simulated device name to its device_id using the trusted mock registry."""
    for item in load_devices(device_path):
        if item.device_name == device_name:
            return item.device_id
    return None


def known_device_ids(device_path: str | Path = "data/mock/devices.json") -> frozenset[str]:
    return frozenset(item.device_id for item in load_devices(device_path))


def validate_tool_call(
    name: str,
    args: object,
    *,
    task_device_id: str | None,
    test_write_tools: frozenset[str] = frozenset(),
    device_path: str | Path = "data/mock/devices.json",
) -> ToolDecision:
    """Validate tool category, strict schema, and target device binding before DB/tool execution."""
    category = classify_tool(name, test_write_tools=test_write_tools)
    if category == "local_device_lookup":
        return ToolDecision(False, category, code="device_scope_violation")
    if category is None:
        return ToolDecision(False, None, code="unknown_tool_denied")
    if not isinstance(args, dict):
        return ToolDecision(False, category, code="invalid_arguments")

    try:
        if category in ("local_device_read", "mcp_device_read"):
            parsed = DeviceIdInput.model_validate(args)
            target_device = parsed.device_id
            req_perm: Literal["read", "write"] | None = "read"
        elif category == "local_device_lookup":
            parsed = DeviceNameInput.model_validate(args)
            target_device = resolve_device_name(parsed.device_name, device_path)
            if target_device is None:
                return ToolDecision(False, category, code="device_access_denied")
            req_perm = "read"
        elif category == "test_write":
            parsed = _TestWriteInput.model_validate(args)
            target_device = parsed.device_id
            req_perm = "write"
        elif category == "public_knowledge":
            KnowledgeInput.model_validate(args)
            target_device = None
            req_perm = None
        elif name == "activate_skill":
            _ActivateSkillInput.model_validate(args)
            target_device = None
            req_perm = None
        else:
            _ReadSkillResourceInput.model_validate(args)
            target_device = None
            req_perm = None
    except ValidationError:
        return ToolDecision(False, category, code="invalid_arguments")

    if target_device is not None:
        if not task_device_id or target_device != task_device_id:
            return ToolDecision(False, category, device_id=target_device, code="device_scope_violation")

    return ToolDecision(True, category, device_id=target_device, required_permission=req_perm)


def authorize_user_for_tool(
    user_row: dict | None,
    perm_row: dict | None,
    decision: ToolDecision,
) -> tuple[bool, str | None]:
    """Check current DB user enabled state, role capability, and device permission."""
    if not decision.allowed:
        return False, decision.code
    if not user_row or not user_row.get("enabled"):
        return False, "user_disabled"
    role = user_row.get("role")
    if decision.required_permission == "write":
        if not role_allows(role, "diagnose_write"):
            return False, "role_forbidden"
        if not perm_row or not perm_row.get("can_write"):
            return False, "device_write_denied"
    elif decision.required_permission == "read":
        if not role_allows(role, "diagnose_read"):
            return False, "role_forbidden"
        if not perm_row or not perm_row.get("can_read"):
            return False, "device_read_denied"
    else:
        if not role_allows(role, "diagnose_read"):
            return False, "role_forbidden"
    return True, None


def sanitize_approval_args(name: str, args: dict, device_id: str | None) -> dict:
    """Return a minimal whitelisted parameter summary for independent approvers."""
    summary: dict[str, Any] = {}
    if device_id is not None:
        summary["device_id"] = device_id
    if isinstance(args, dict):
        for key in ("field", "unit", "action", "value", "mode"):
            if key in args:
                summary[key] = args[key]
    return summary
