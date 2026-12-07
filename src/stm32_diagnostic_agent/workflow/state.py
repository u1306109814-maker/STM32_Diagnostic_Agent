"""定义串行工作流的输入、模拟上下文和节点间状态。"""

from typing import Literal, NotRequired, TypedDict


class DiagnosisContext(TypedDict):
    """记录演示所用的症状文本及模拟标记。"""

    simulated: Literal[True]
    symptom: str


class WorkflowState(TypedDict):
    """query 由调用方提供，其余字段由节点依次写入。"""

    query: str
    diagnosis_context: NotRequired[DiagnosisContext]
    result: NotRequired[str]
    visited_nodes: NotRequired[list[str]]
