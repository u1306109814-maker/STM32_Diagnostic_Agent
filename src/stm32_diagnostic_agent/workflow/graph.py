"""使用 LangGraph Graph API 编译模拟图和有条件路由的诊断图。"""

from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from functools import partial

from langchain_core.messages import AIMessage, BaseMessage

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.context import ContextBuilder
from stm32_diagnostic_agent.rag.hybrid import Mode
from stm32_diagnostic_agent.rag.result_control import RerankedRetriever
from stm32_diagnostic_agent.workflow.diagnosis import (
    finalize_diagnosis,
    generate_diagnosis,
    insufficient_evidence,
    retrieve_knowledge,
    route_after_retrieval,
)
from stm32_diagnostic_agent.workflow.nodes import finalize, prepare_diagnosis, validate_input
from stm32_diagnostic_agent.workflow.state import DiagnosisWorkflowState, WorkflowState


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


def build_diagnosis_workflow(
    llm: LLMClient | None, retriever: RerankedRetriever, *,
    mode: Mode = "hybrid", metadata_filter: Mapping[str, str] | None = None,
    context_builder: ContextBuilder | None = None,
    invoke: Callable[[Sequence[BaseMessage]], AIMessage] | None = None,
    node_scope: Callable[[str], AbstractContextManager] | None = None,
) -> CompiledStateGraph:
    """绑定依赖并编译真实诊断图，检索成功后按可用证据选择唯一路径。"""
    graph = StateGraph(DiagnosisWorkflowState)
    if invoke is None:
        if llm is None:
            raise ValueError("知识诊断需要模型入口。")
        invoke = llm.invoke

    def register(name, node):
        """按需包裹节点执行；两种入口共用相同的节点和边。"""
        if node_scope is None:
            graph.add_node(name, node)
            return

        def observed(state: DiagnosisWorkflowState):
            """在父图提供的执行作用域中运行原节点。"""
            with node_scope(name):
                return node(state)

        graph.add_node(name, observed)

    register("validate_input", validate_input)
    register("retrieve_knowledge", partial(
        retrieve_knowledge, retriever=retriever, context_builder=context_builder or ContextBuilder(),
        mode=mode, metadata_filter=dict(metadata_filter) if metadata_filter is not None else None,
    ))
    register("generate_diagnosis", partial(generate_diagnosis, invoke=invoke))
    register("insufficient_evidence", insufficient_evidence)
    register("finalize", finalize_diagnosis)
    graph.add_edge(START, "validate_input")
    graph.add_edge("validate_input", "retrieve_knowledge")
    graph.add_conditional_edges(
        "retrieve_knowledge",
        route_after_retrieval,
        {"has_evidence": "generate_diagnosis", "no_evidence": "insufficient_evidence"},
    )
    graph.add_edge("generate_diagnosis", "finalize")
    graph.add_edge("insufficient_evidence", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()
