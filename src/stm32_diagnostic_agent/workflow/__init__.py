"""提供独立于阶段一 Agent 的最小 LangGraph 工作流。"""

from stm32_diagnostic_agent.workflow.graph import build_workflow
from stm32_diagnostic_agent.workflow.state import WorkflowState

__all__ = ["WorkflowState", "build_workflow"]
