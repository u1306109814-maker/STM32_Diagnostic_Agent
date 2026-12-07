"""模块化诊断的统一 JSON 契约，复用阶段一的分析、读数和来源模型。"""

from typing import Literal

from pydantic import Field, model_validator

from stm32_diagnostic_agent.schemas.diagnosis import DeviceReading, DiagnosisAnalysis, NonEmpty, ReportModel, ReportReference

DiagnosisMode = Literal["knowledge", "parallel"]
DiagnosisStatus = Literal["completed", "partial", "insufficient", "budget_exhausted", "timed_out", "failed"]


class ModularSource(ReportReference):
    """已通过子图引用验证的来源及已知模拟标记。"""

    simulated: bool | None


class CheckResult(ReportModel):
    """程序根据实际执行结果填写的并行分项。"""

    task_id: NonEmpty
    task_type: Literal["knowledge", "voltage", "temperature", "fault_code"]
    status: Literal["ok", "insufficient", "failed", "budget_exhausted", "timed_out"]
    started: bool
    simulated: bool | None
    duration_seconds: float = Field(ge=0)
    error_category: str | None = None
    chunk_ids: list[str]
    reading: DeviceReading | None = None


class ModularEvidence(ReportModel):
    """统计被提交给综合节点的知识证据，并关联真实执行的模拟读数。"""

    knowledge_chunk_ids: list[str]
    device_task_ids: list[str]


class TokenTotals(ReportModel):
    """已由供应商返回并解析的用量汇总。"""

    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)


class ModularTokenUsage(ReportModel):
    """区分已知用量、未知用量和模型尝试数。"""

    input_tokens: int | None = Field(ge=0)
    output_tokens: int | None = Field(ge=0)
    total_tokens: int | None = Field(ge=0)
    known_totals: TokenTotals | None
    known_attempts: int = Field(ge=0)
    unknown_attempts: int = Field(ge=0)


class ModularExecution(ReportModel):
    """程序观测的父子图路径和计数，独立于模型输出。"""

    parent_nodes: list[str]
    child_nodes: list[str]
    model_calls: int = Field(ge=0)
    model_request_attempts: int = Field(ge=0)
    checks_started: int = Field(ge=0)
    http_request_attempts: int = Field(ge=0)
    max_requests: int = Field(ge=0)
    elapsed_seconds: float = Field(ge=0)
    token_usage: ModularTokenUsage
    trace_id: str
    trace_file: str | None


class ModularDiagnosisReport(ReportModel):
    """可信执行元数据、证据和受校验的模型分析组成的统一报告。"""

    query: NonEmpty
    diagnosis_mode: DiagnosisMode
    status: DiagnosisStatus
    exit_reason: NonEmpty
    summary: NonEmpty
    analysis: DiagnosisAnalysis | None
    evidence: ModularEvidence
    sources: list[ModularSource]
    task_results: list[CheckResult]
    limitations: list[NonEmpty]
    contains_simulated_data: bool
    execution: ModularExecution

    @model_validator(mode="after")
    def verify_provenance(self):
        """要求已完成报告含分析和实际证据，并保持引用、读数关联一致。"""
        has_evidence = bool(self.evidence.knowledge_chunk_ids or self.evidence.device_task_ids)
        if self.status == "completed" and (self.analysis is None or not has_evidence):
            raise ValueError("已完成报告必须包含分析及证据。")
        if self.analysis is not None and self.analysis.reference_ids != [source.reference_id for source in self.sources]:
            raise ValueError("模型引用必须与已验证来源一致。")
        if self.evidence.device_task_ids != [task.task_id for task in self.task_results if task.reading is not None]:
            raise ValueError("设备证据必须绑定到实际分项。")
        return self
