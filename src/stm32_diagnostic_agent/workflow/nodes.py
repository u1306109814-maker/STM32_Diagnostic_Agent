"""实现只读 State 并返回局部更新的三个同步节点。"""

from langchain_core.messages import AIMessage, HumanMessage

from stm32_diagnostic_agent.workflow.state import DiagnosisContext, WorkflowState


def validate_input(state: WorkflowState) -> dict[str, object]:
    """校验输入，返回规范化问题、本节点记录和对应的 HumanMessage。"""
    query = state.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("请输入非空的问题文本。")
    query = query.strip()
    return {"query": query, "visited_nodes": ["validate_input"], "messages": [HumanMessage(content=query)]}


def prepare_diagnosis(state: WorkflowState) -> dict[str, object]:
    """根据已校验的问题构造模拟上下文，只返回本节点记录。"""
    context: DiagnosisContext = {"simulated": True, "symptom": state["query"]}
    return {
        "diagnosis_context": context,
        "visited_nodes": ["prepare_diagnosis"],
    }


def finalize(state: WorkflowState) -> dict[str, object]:
    """根据模拟症状生成固定格式的演示结果，并追加对应的 AIMessage。"""
    symptom = state["diagnosis_context"]["symptom"]
    result = f"模拟演示：已记录症状「{symptom}」，等待进一步排查。"
    return {
        "result": result,
        "visited_nodes": ["finalize"],
        "messages": [AIMessage(content=result)],
    }
