"""真实 RAG 联调命令，沿用现有 Embedding、Rerank 和 LLM 环境。"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

import httpx
from langchain_core.messages import AIMessage, BaseMessage

from stm32_diagnostic_agent.config import load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.answer import RAGAnswerer
from stm32_diagnostic_agent.rag.context import ContextBuilder
from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient, EmbeddingError
from stm32_diagnostic_agent.rag.hybrid import HybridRetriever, RRFConfig
from stm32_diagnostic_agent.rag.keyword import BM25Retriever
from stm32_diagnostic_agent.rag.rerank_settings import SiliconFlowSettings, load_rerank_settings
from stm32_diagnostic_agent.rag.reranker import CohereReranker, SiliconFlowReranker
from stm32_diagnostic_agent.rag.result_control import RerankedRetriever
from stm32_diagnostic_agent.rag.retrieval import VectorRetriever
from stm32_diagnostic_agent.rag.settings import load_rag_settings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


def _invoke_llm(messages: Sequence[BaseMessage]) -> AIMessage:
    """仅在需要生成时读取原 LLM 配置并调用现有客户端。"""
    return LLMClient(load_settings()).invoke(messages)


def main(argv: Sequence[str] | None = None) -> int:
    """读取命令行参数，展示回答、校验状态和可选检索细节。"""
    parser = argparse.ArgumentParser(description="用已有知识库执行 RAG 问答")
    parser.add_argument("question")
    parser.add_argument("--mode", choices=["hybrid", "vector", "keyword"], default="hybrid")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-context-chars", type=int, default=6000)
    parser.add_argument("--chip-model")
    parser.add_argument("--file-type")
    parser.add_argument("--source")
    parser.add_argument("--show-retrieval", action="store_true")
    parser.add_argument("--show-context", action="store_true")
    args = parser.parse_args(argv)
    conditions = {
        name: getattr(args, name) for name in ("chip_model", "file_type", "source")
        if getattr(args, name) is not None
    }
    try:
        builder = ContextBuilder(args.max_context_chars)
        controls, provider = load_rerank_settings(enabled=args.rerank)
        settings, storage = load_rag_settings()
        index = ChromaIndex(
            storage, EmbeddingClient(settings), settings,
            expected_dimension=settings.dimension, create_if_missing=False,
        )
        config = RRFConfig(vector_candidates=controls.candidate_k, keyword_candidates=controls.candidate_k)
        retrieval = HybridRetriever(VectorRetriever(index), BM25Retriever(index), config)
        with httpx.Client() as client:
            reranker = None
            if isinstance(provider, SiliconFlowSettings):
                reranker = SiliconFlowReranker(provider, client)
            elif provider is not None:
                reranker = CohereReranker(provider, client)
            selector = RerankedRetriever(retrieval, controls, reranker)
            output = RAGAnswerer(selector, _invoke_llm, builder).ask(
                args.question, mode=args.mode, metadata_filter=conditions,
            )
    except (ConfigurationError, EmbeddingError, VectorStoreError, ValueError) as error:
        print(f"RAG 初始化或参数校验失败：{error}")
        return 1
    fields = vars(output).copy()
    if not args.show_retrieval:
        fields.pop("retrieval")
    if not args.show_context:
        fields.pop("context")
    for name in ("citations", "diagnostics", "retrieval", "context"):
        if fields.get(name) is not None:
            fields[name] = asdict(fields[name])
    print(json.dumps(fields, ensure_ascii=False, indent=2))
    return int(output.status == "failed" or output.citations.status in ("invalid", "missing"))


if __name__ == "__main__":
    raise SystemExit(main())
