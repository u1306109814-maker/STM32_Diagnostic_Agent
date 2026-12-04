"""定义模拟设备事实、模型分析及诊断报告的边界。"""

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from stm32_diagnostic_agent.exceptions import ErrorKind

DeviceId = Annotated[str, Field(pattern=r"^SIM-[0-9]{3}$")]
NonEmpty = Annotated[str, Field(min_length=1)]
ReferenceId = Annotated[str, Field(pattern=r"^S[1-9][0-9]*$", max_length=12)]


class ReportModel(BaseModel):
    """对输入执行严格校验，避免额外字段和非有限读数。"""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True)


class DeviceReading(ReportModel):
    """程序从工具回执提取的设备信息。缺失或相互矛盾的字段使用 null。"""

    device_id: DeviceId
    simulated: Literal[True] = True
    device_name: NonEmpty | None = None
    state: Literal["normal", "fault"] | None = None
    temperature_c: float | None = Field(default=None, ge=-273.15)
    voltage_v: float | None = Field(default=None, ge=0)
    fault_code: NonEmpty | None = None


class DeviceObservation(ReportModel):
    """保留单次成功读数及调用 ID，用于追查冲突。"""

    call_id: NonEmpty
    tool: Literal["get_device_id", "read_temperature", "read_voltage", "read_fault_code"]
    reading: DeviceReading


class DiagnosisAnalysis(ReportModel):
    """模型只生成此结构。原因是待验证假设，风险仅用于模拟分析。"""

    risk_level: Literal["unknown", "low", "medium", "high"]
    possible_causes: list[NonEmpty]
    troubleshooting: list[NonEmpty]
    summary: NonEmpty
    data_insufficient: bool
    reference_ids: list[ReferenceId]


class ReportReference(ReportModel):
    """本地按任务编号恢复的原始知识块及来源 Metadata。"""

    reference_id: ReferenceId
    chunk_id: NonEmpty
    metadata: dict[str, Any]


class EvidenceIssue(ReportModel):
    """程序记录证据缺失、无效或冲突的具体位置。"""

    code: str
    call_id: str | None = None
    device_id: DeviceId | None = None
    field: str | None = None
    chunk_id: str | None = None


class DiagnosisReport(ReportModel):
    """最终 JSON。事实、模型分析及来源分别由程序组装。"""

    status: Literal["completed", "partial", "failed", "limit_reached"]
    agent_status: Literal["completed", "failed", "limit_reached"]
    simulated: Literal[True] = True
    devices: list[DeviceReading]
    observations: list[DeviceObservation]
    analysis: DiagnosisAnalysis | None
    references: list[ReportReference]
    data_insufficient: bool
    citation_status: Literal["valid", "missing", "invalid", "not_applicable", "not_checked"]
    invalid_reference_ids: list[str] = Field(default_factory=list)
    issues: list[EvidenceIssue]
    error_code: str | None = None
    error_kind: ErrorKind | None = None
    original_error_type: str | None = None
    http_status: int | None = None
    rerank_fallbacks: dict[str, str | None] = Field(default_factory=dict)
    evidence_sources: list[ReportReference] = Field(default_factory=list)
