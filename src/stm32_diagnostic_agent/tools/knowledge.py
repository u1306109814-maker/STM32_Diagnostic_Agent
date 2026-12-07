"""将现有 RAG 结果控制封装为只检索原始块的 LangChain 工具。"""

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict
from typing import Annotated

import httpx
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient
from stm32_diagnostic_agent.rag.hybrid import HybridRetriever, Mode, RRFConfig
from stm32_diagnostic_agent.rag.keyword import BM25Retriever
from stm32_diagnostic_agent.rag.rerank_settings import SiliconFlowSettings, load_rerank_settings
from stm32_diagnostic_agent.rag.reranker import CohereReranker, SiliconFlowReranker
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RerankedRetriever
from stm32_diagnostic_agent.rag.retrieval import VectorRetriever
from stm32_diagnostic_agent.rag.settings import load_rag_settings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex

FilterText = Annotated[str, Field(min_length=1)]


class KnowledgeInput(BaseModel):
    """描述搜索模式和现有 Metadata 的精确匹配条件。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    query: str = Field(min_length=1, description="STM32 技术问题或关键词")
    mode: Mode = Field(default="hybrid", description="混合、向量或关键词检索")
    chip_model: FilterText | None = Field(default=None, description="精确匹配芯片型号")
    file_type: FilterText | None = Field(default=None, description="精确匹配文档类型，如 markdown")
    source: FilterText | None = Field(default=None, description="知识根目录内的相对来源路径")


@contextmanager
def open_knowledge_retriever(*, rerank: bool | None = None) -> Iterator[RerankedRetriever]:
    """按已有配置打开只读知识库，供调用方在 HTTP 客户端生命周期内复用。"""
    controls, provider = load_rerank_settings() if rerank is None else load_rerank_settings(enabled=rerank)
    settings, storage = load_rag_settings()
    index = ChromaIndex(
        storage, EmbeddingClient(settings), settings,
        expected_dimension=settings.dimension, create_if_missing=False,
    )
    config = RRFConfig(vector_candidates=controls.candidate_k, keyword_candidates=controls.candidate_k)
    hybrid = HybridRetriever(VectorRetriever(index), BM25Retriever(index), config)
    with httpx.Client() as client:
        reranker = None
        if isinstance(provider, SiliconFlowSettings):
            reranker = SiliconFlowReranker(provider, client)
        elif provider is not None:
            reranker = CohereReranker(provider, client)
        yield RerankedRetriever(hybrid, controls, reranker)


def retrieve_knowledge(query: str, mode: Mode, filters: dict[str, str]) -> ControlledResults:
    """沿用只读查询路径，返回第 4.5 步控制后的文本块。"""
    with open_knowledge_retriever() as retriever:
        return retriever.search(query, mode=mode, metadata_filter=filters)


def create_knowledge_tool(
    retrieve: Callable[[str, Mode, dict[str, str]], ControlledResults] = retrieve_knowledge,
) -> StructuredTool:
    """绑定检索入口，构造时只生成工具定义。"""
    def search_knowledge(
        query: str, mode: Mode = "hybrid", chip_model: str | None = None,
        file_type: str | None = None, source: str | None = None,
    ) -> dict:
        """查询 STM32 技术知识库，返回证据块原文和来源 Metadata。"""
        filters = {
            key: value for key, value in (("chip_model", chip_model), ("file_type", file_type), ("source", source))
            if value is not None
        }
        result = retrieve(query, mode, filters)
        return {
            "status": "ok" if result.results else ("filtered" if result.before else "empty"),
            "mode": mode,
            "rerank_status": result.status,
            "rerank_error_code": result.error_code,
            "rerank_error_kind": result.error_kind,
            "rerank_http_status": result.error_status_code,
            "used_chars": result.used_chars,
            "results": [asdict(chunk) for chunk in result.results],
        }

    return StructuredTool.from_function(search_knowledge, args_schema=KnowledgeInput)
