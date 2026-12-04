"""从已有 Agent 消息中恢复设备事实和知识库来源。"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from stm32_diagnostic_agent.rag.context import SourceReference
from stm32_diagnostic_agent.schemas.diagnosis import DeviceObservation, DeviceReading, EvidenceIssue

_READ_FIELDS = {
    "read_temperature": ("temperature_c", "°C"),
    "read_voltage": ("voltage_v", "V"),
    "read_fault_code": ("fault_code", None),
}
_MERGE_FIELDS = ("device_name", "state", "temperature_c", "voltage_v", "fault_code")
_TOOLS = {*_READ_FIELDS, "get_device_id", "search_knowledge"}
_Chunks = dict[str, tuple[str, dict]]


@dataclass
class ReportEvidence:
    """保存按设备聚合的读数、原始观测和任务范围内的来源映射。"""

    observations: list[DeviceObservation] = field(default_factory=list)
    devices: list[DeviceReading] = field(default_factory=list)
    issues: list[EvidenceIssue] = field(default_factory=list)
    sources: dict[str, SourceReference] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    rerank_fallbacks: dict[str, str | None] = field(default_factory=dict)

    @property
    def insufficient(self) -> bool:
        """读数缺失、来源为空或证据异常时要求保守诊断。"""
        return bool(
            not self.devices or not self.sources or self.issues
            or any(getattr(device, key) is None for device in self.devices for key in _MERGE_FIELDS)
        )


def _read_observation(message: ToolMessage, args: dict, body: dict) -> DeviceObservation:
    """验证回执属于目标设备，并且只接受当前工具负责的读数。"""
    tool, call_id = message.name, message.tool_call_id
    if tool == "get_device_id":
        if body.get("device_name") != args.get("device_name"):
            raise ValueError
        fields = {}
    else:
        key, unit = _READ_FIELDS[tool]
        if body.get("device_id") != args.get("device_id") or body.get(key) is None:
            raise ValueError
        if unit is not None and body.get("unit") != unit:
            raise ValueError
        fields = {key: body[key]}
    if body.get("simulated") is not True or body.get("device_name") is None or body.get("device_state") is None:
        raise ValueError
    reading = DeviceReading(
        device_id=body.get("device_id"), device_name=body["device_name"], state=body["device_state"], **fields,
    )
    return DeviceObservation(call_id=call_id, tool=tool, reading=reading)


def _merge_readings(evidence: ReportEvidence) -> list[DeviceReading]:
    """按设备编号合并一致读数，冲突字段置空并保留单次观测。"""
    by_device: dict[str, list[DeviceReading]] = {}
    name_owners: dict[str, set[str]] = {}
    for observation in evidence.observations:
        reading = observation.reading
        by_device.setdefault(reading.device_id, []).append(reading)
        if reading.device_name is not None:
            name_owners.setdefault(reading.device_name, set()).add(reading.device_id)

    devices = []
    for device_id, readings in by_device.items():
        fields = {}
        for key in _MERGE_FIELDS:
            values = {getattr(reading, key) for reading in readings} - {None}
            if len(values) > 1:
                evidence.issues.append(EvidenceIssue(code="device_conflict", device_id=device_id, field=key))
            elif values:
                value = next(iter(values))
                if key == "device_name" and len(name_owners[value]) > 1:
                    evidence.issues.append(EvidenceIssue(code="device_name_conflict", device_id=device_id, field=key))
                else:
                    fields[key] = value
        devices.append(DeviceReading(device_id=device_id, **fields))
    return devices


def _read_chunks(body: dict, call_id: str, chunks: _Chunks, conflicts: set[str], issues: list[EvidenceIssue]) -> None:
    """保留有效块，发现同一 Chunk ID 对应不同内容或来源时剔除该块。"""
    rows = body.get("results")
    if not isinstance(rows, list) or not rows:
        issues.append(EvidenceIssue(code="invalid_knowledge_result", call_id=call_id))
        return
    for row in rows:
        hit = row.get("hit") if isinstance(row, dict) else None
        if not isinstance(hit, dict):
            issues.append(EvidenceIssue(code="invalid_knowledge_result", call_id=call_id))
            continue
        chunk_id, body_text, metadata = (hit.get(key) for key in ("chunk_id", "text", "metadata"))
        if (not isinstance(chunk_id, str) or not chunk_id.strip()
                or not isinstance(body_text, str) or not body_text.strip()
                or not isinstance(metadata, dict) or not isinstance(metadata.get("source"), str)
                or not metadata["source"].strip() or metadata.get("chunk_id", chunk_id) != chunk_id):
            issues.append(EvidenceIssue(code="invalid_knowledge_result", call_id=call_id))
            continue
        if chunk_id in conflicts:
            continue
        item = (body_text, metadata)
        if chunk_id in chunks and chunks[chunk_id] != item:
            del chunks[chunk_id]
            conflicts.add(chunk_id)
            issues.append(EvidenceIssue(code="chunk_conflict", call_id=call_id, chunk_id=chunk_id))
        else:
            chunks[chunk_id] = item


def collect_report_evidence(messages: Sequence[BaseMessage]) -> ReportEvidence:
    """按模型请求 ID 和工具名称匹配已有回执，不再次执行工具。"""
    evidence = ReportEvidence()
    pending = {}
    chunks: _Chunks = {}
    conflicts: set[str] = set()
    for message in messages:
        if isinstance(message, AIMessage):
            pending = {
                call["id"]: call for call in [*message.tool_calls, *message.invalid_tool_calls]
                if call["name"] in _TOOLS
            }
        if not isinstance(message, ToolMessage) or message.name not in _TOOLS:
            continue
        call_id = message.tool_call_id
        call = pending.pop(call_id, None)
        if call is None or call["name"] != message.name:
            evidence.issues.append(EvidenceIssue(code="unmatched_tool_result", call_id=call_id))
            continue
        if message.status != "success":
            evidence.issues.append(EvidenceIssue(code="tool_failed", call_id=call_id))
            continue
        try:
            body = json.loads(message.content)
        except (ValueError, TypeError):
            body = None
        if not isinstance(body, dict):
            evidence.issues.append(EvidenceIssue(code="invalid_tool_result", call_id=call_id))
            continue
        if message.name == "search_knowledge" and body.get("rerank_status") == "fallback":
            error_code = body.get("rerank_error_code")
            evidence.rerank_fallbacks[call_id] = error_code if isinstance(error_code, str) else None
        if body.get("status") != "ok":
            if message.name == "search_knowledge" and body.get("status") in ("empty", "filtered"):
                continue
            code = "device_not_found" if body.get("status") == "not_found" else "invalid_tool_result"
            evidence.issues.append(EvidenceIssue(code=code, call_id=call_id))
            continue
        if message.name == "search_knowledge":
            _read_chunks(body, call_id, chunks, conflicts, evidence.issues)
        else:
            try:
                if not isinstance(call["args"], dict):
                    raise ValueError
                evidence.observations.append(_read_observation(message, call["args"], body))
            except ValueError:
                # Pydantic 的 ValidationError 也是 ValueError。
                evidence.issues.append(EvidenceIssue(code="invalid_device_result", call_id=call_id))

    evidence.devices = _merge_readings(evidence)
    for number, (chunk_id, (body_text, metadata)) in enumerate(chunks.items(), start=1):
        label = f"S{number}"
        evidence.sources[label] = SourceReference(label, chunk_id, metadata)
        evidence.texts[label] = body_text
    return evidence
