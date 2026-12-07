"""实现只读 State 并返回局部更新的三个同步节点。"""

from stm32_diagnostic_agent.workflow.state import DiagnosisContext, WorkflowState


def validate_input(state: WorkflowState) -> dict[str, object]:
    """校验并去除输入首尾空白，记录本次运行的首个节点。"""
    query = state.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ValueError("请输入非空的问题文本。")
    return {"query": query.strip(), "visited_nodes": ["validate_input"]}


def prepare_diagnosis(state: WorkflowState) -> dict[str, object]:
    """根据已校验的问题构造模拟上下文，返回新建的节点记录列表。"""
    context: DiagnosisContext = {"simulated": True, "symptom": state["query"]}
    return {
        "diagnosis_context": context,
        "visited_nodes": [*state["visited_nodes"], "prepare_diagnosis"],
    }


def finalize(state: WorkflowState) -> dict[str, object]:
    """根据上一步的模拟症状生成固定格式的演示结果。"""
    symptom = state["diagnosis_context"]["symptom"]
    return {
        "result": f"模拟演示：已记录症状「{symptom}」，等待进一步排查。",
        "visited_nodes": [*state["visited_nodes"], "finalize"],
    }
