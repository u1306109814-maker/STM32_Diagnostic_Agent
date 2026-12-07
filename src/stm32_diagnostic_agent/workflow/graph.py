"""使用 LangGraph Graph API 装配并编译固定顺序的流程。"""

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from stm32_diagnostic_agent.workflow.nodes import finalize, prepare_diagnosis, validate_input
from stm32_diagnostic_agent.workflow.state import WorkflowState


def build_workflow() -> CompiledStateGraph:
    """返回可用 invoke 运行的编译图，入口状态只需包含 query。"""
    graph = StateGraph(WorkflowState)
    graph.add_node("validate_input", validate_input)
    graph.add_node("prepare_diagnosis", prepare_diagnosis)
    graph.add_node("finalize", finalize)
    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "prepare_diagnosis")
    graph.add_edge("prepare_diagnosis", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
