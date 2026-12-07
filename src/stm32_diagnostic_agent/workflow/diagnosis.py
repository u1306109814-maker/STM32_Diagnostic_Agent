"""复用阶段一检索和模型接口，返回真实诊断图各节点的局部更新。"""

from collections.abc import Callable, Mapping, Sequence
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage

from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.rag.citations import validate_citations
from stm32_diagnostic_agent.rag.context import ContextBuilder, SourceReference
from stm32_diagnostic_agent.rag.hybrid import Mode
from stm32_diagnostic_agent.rag.prompt import INSUFFICIENT_PREFIX, build_rag_messages
from stm32_diagnostic_agent.rag.result_control import RerankedRetriever
from stm32_diagnostic_agent.workflow.state import DiagnosisWorkflowState

_SIMULATED_SOURCES = {"simulated_startup.md", "simulated_faults.txt"}


def source_simulated(reference: SourceReference) -> bool | None:
    """保留显式标记，并识别默认知识库的已知模拟文档。其余来源为未知。"""
    marker = reference.metadata.get("simulated")
    if isinstance(marker, bool):
        return marker
    return True if reference.metadata.get("source") in _SIMULATED_SOURCES else None


def retrieve_knowledge(
    state: DiagnosisWorkflowState, *, retriever: RerankedRetriever, context_builder: ContextBuilder,
    mode: Mode, metadata_filter: Mapping[str, str] | None,
) -> dict[str, object]:
    """调用注入的检索器一次，保留原始选中块和 ContextBuilder 的引用映射。"""
    retrieval = retriever.search(state["query"], mode=mode, metadata_filter=metadata_filter)
    references = context_builder.build(retrieval.results)
    return {
        "retrieval_results": retrieval.results,
        "retrieval_status": "ok" if retrieval.results else ("filtered" if retrieval.before else "empty"),
        "rerank_status": retrieval.status,
        "rerank_error_code": retrieval.error_code,
        "diagnosis_context": {"simulated": True, "symptom": state["query"], "references": references},
        "visited_nodes": ["retrieve_knowledge"],
    }


def route_after_retrieval(state: DiagnosisWorkflowState) -> Literal["has_evidence", "no_evidence"]:
    """根据已组装的引用映射选择分支，不修改状态或发起请求。"""
    sources = state["diagnosis_context"]["references"].sources
    return "has_evidence" if sources else "no_evidence"


def insufficient_evidence(state: DiagnosisWorkflowState) -> dict[str, object]:
    """为无可用资料的分支生成固定说明，保留原消息历史。"""
    return {
        "result": f"{INSUFFICIENT_PREFIX}：没有可提交给模型的知识资料。",
        "visited_nodes": ["insufficient_evidence"],
    }


def generate_diagnosis(
    state: DiagnosisWorkflowState, *, invoke: Callable[[Sequence[BaseMessage]], AIMessage],
) -> dict[str, object]:
    """以已有 RAG Prompt 调用无工具模型一次，保存完整 AIMessage。"""
    context = state["diagnosis_context"]["references"]
    system, question = build_rag_messages(state["query"], context)
    simulated_ids = ", ".join(label for label, ref in context.sources.items() if source_simulated(ref))
    rules = "根据资料提供故障原因假设和排查思路。本流程没有连接设备或获取真实设备读数。"
    rules += "模拟资料仅为示例，不得将其描述为现场检测结果。"
    if simulated_ids:
        rules += f"这些编号对应模拟资料：{simulated_ids}。"
    # 调用时用含证据的消息替代当前问题，State 仍只保留原来的 HumanMessage。
    response = invoke([SystemMessage(content=system.text + "\n" + rules), *state["messages"][:-1], question])
    if response.tool_calls or response.invalid_tool_calls:
        raise LLMError("诊断模型返回了意外的工具调用。", code="unexpected_tool_call")
    if response.response_metadata.get("finish_reason") in ("length", "content_filter"):
        raise LLMError("诊断模型回答未完整结束。", code="incomplete_answer")
    result = response.text.strip()
    if not result:
        raise LLMError("诊断模型未返回文本。", code="empty_answer")
    return {"result": result, "messages": [response], "visited_nodes": ["generate_diagnosis"]}


def finalize_diagnosis(state: DiagnosisWorkflowState) -> dict[str, object]:
    """校验分支提供的结果，并按本地引用映射统一整理来源和状态。"""
    references = state["diagnosis_context"]["references"].sources
    result = state["result"]
    insufficient = result.startswith(INSUFFICIENT_PREFIX)
    citations = validate_citations(result, references, insufficient=insufficient)
    status = "insufficient" if insufficient else "answered"
    if citations.status in ("invalid", "missing"):
        status = "failed"
        result = "模型诊断结果未通过引用校验。"
    return {"result": result, "status": status, "sources": citations, "visited_nodes": ["finalize"]}
