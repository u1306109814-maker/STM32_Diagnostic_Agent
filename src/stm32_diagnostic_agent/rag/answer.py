"""串联已有检索、来源映射、消息和 LLM，返回有明确阶段状态的问答结果。"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage

from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.context import ContextBuilder as ModelContextBuilder
from stm32_diagnostic_agent.rag.citations import Citations, validate_citations
from stm32_diagnostic_agent.rag.context import BuiltContext, ContextBuilder
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.hybrid import Mode
from stm32_diagnostic_agent.rag.prompt import INSUFFICIENT_PREFIX, build_rag_messages
from stm32_diagnostic_agent.rag.reranker import RerankError
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RerankedRetriever
from stm32_diagnostic_agent.rag.retrieval import validate_search
from stm32_diagnostic_agent.rag.vector_store import VectorStoreError


@dataclass(frozen=True)
class RAGDiagnostics:
    """统计字符、模型回报的 Token 及各阶段错误分类。"""

    selected_body_chars: int = 0
    sent_body_chars: int = 0
    context_chars: int = 0
    prompt_chars: int = 0
    input_tokens: int | None = None
    output_tokens: int | None = None
    error_code: str | None = None
    rerank_error_code: str | None = None
    omitted_chunk_ids: tuple[str, ...] = ()
    unsubmitted_chunk_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class RAGAnswer:
    """携带回答、来源校验、各阶段状态及按需展示的检索和上下文详情。"""

    answer: str
    status: Literal["answered", "insufficient", "failed"]
    retrieval_status: Literal["ok", "empty", "filtered", "failed"]
    rerank_status: Literal["applied", "disabled", "empty", "fallback", "failed", "not_run"]
    citations: Citations
    diagnostics: RAGDiagnostics
    retrieval: ControlledResults | None = None
    context: BuiltContext | None = None


class RAGAnswerer:
    """复用第 4.5 步检索器及现有 LLMClient.invoke 兼容接口。"""

    def __init__(
        self, retriever: RerankedRetriever, invoke: Callable[[Sequence[BaseMessage]], AIMessage],
        context_builder: ContextBuilder | None = None,
    ) -> None:
        """接收检索器、生成调用和可选上下文构建器。"""
        self.retriever = retriever
        self.invoke = invoke
        self.context_builder = context_builder if context_builder is not None else ContextBuilder()

    def ask(
        self, question: str, *, mode: Mode = "hybrid", metadata_filter: Mapping[str, str] | None = None,
    ) -> RAGAnswer:
        """回答一次问题，仅在存在已组装的资料时调用 LLM。"""
        validate_search(question, 1, metadata_filter)
        if mode not in ("hybrid", "vector", "keyword"):
            raise ValueError("mode 必须是 hybrid、vector 或 keyword")
        question = question.strip()
        try:
            retrieval = self.retriever.search(question, metadata_filter=metadata_filter, mode=mode)
        except (EmbeddingError, VectorStoreError, RerankError) as error:
            failed_rerank = isinstance(error, RerankError)
            return RAGAnswer(
                "重排序失败，未生成回答。" if failed_rerank else "知识库检索失败，未生成回答。",
                "failed", "failed", "failed" if failed_rerank else "not_run", Citations("not_checked"),
                RAGDiagnostics(error_code=error.code, rerank_error_code=error.code if failed_rerank else None),
            )
        context = self.context_builder.build(retrieval.results)
        submitted = {source.chunk_id for source in context.sources.values()}
        submitted.update(
            equivalent["chunk_id"] for source in context.sources.values()
            for equivalent in source.metadata.get("equivalent_sources", ())
        )
        diagnostics = RAGDiagnostics(
            selected_body_chars=retrieval.used_chars, sent_body_chars=context.body_chars,
            context_chars=context.context_chars, omitted_chunk_ids=context.omitted_chunk_ids,
            rerank_error_code=retrieval.error_code,
            unsubmitted_chunk_ids=tuple(dict.fromkeys(
                item.hit.chunk_id for item in retrieval.before if item.hit.chunk_id not in submitted
            )),
        )
        retrieval_status = "ok" if retrieval.results else ("filtered" if retrieval.before else "empty")
        if not context.sources:
            reason = {
                "ok": "最终文本块均超出组装后的参考资料预算。",
                "filtered": "候选未通过检索结果控制。",
                "empty": "未检索到匹配的知识库资料。",
            }[retrieval_status]
            return RAGAnswer(
                f"{INSUFFICIENT_PREFIX}：{reason}", "insufficient", retrieval_status, retrieval.status,
                Citations("not_applicable"), diagnostics, retrieval, context,
            )
        messages = build_rag_messages(question, context)
        diagnostics = replace(diagnostics, prompt_chars=sum(len(message.content) for message in messages))
        try:
            projected = ModelContextBuilder().build(messages)
            response = self.invoke(list(projected.messages))
            if response.response_metadata.get("finish_reason") in ("length", "content_filter"):
                raise LLMError("模型回答未完整结束", code="incomplete_answer")
            answer = response.text.strip()
            if not answer:
                raise LLMError("模型未返回文本回答", code="empty_answer")
        except (ConfigurationError, LLMError) as error:
            return RAGAnswer(
                "LLM 生成失败，未获得回答。", "failed", retrieval_status, retrieval.status,
                Citations("not_checked", uncited=tuple(context.sources.values())),
                replace(diagnostics, error_code=error.code if isinstance(error, LLMError) else "llm_configuration"),
                retrieval, context,
            )
        insufficient = answer.startswith(INSUFFICIENT_PREFIX)
        usage = response.usage_metadata or {}
        diagnostics = replace(
            diagnostics, input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
        )
        return RAGAnswer(
            answer, "insufficient" if insufficient else "answered", retrieval_status, retrieval.status,
            validate_citations(answer, context.sources, insufficient=insufficient), diagnostics, retrieval, context,
        )
