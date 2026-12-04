"""对比同一次混合检索的 RRF 与 Rerank 排名及来源。"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

import httpx

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient, EmbeddingError
from stm32_diagnostic_agent.rag.hybrid import HybridRetriever, RRFConfig
from stm32_diagnostic_agent.rag.keyword import BM25Retriever
from stm32_diagnostic_agent.rag.rerank_settings import SiliconFlowSettings, load_rerank_settings
from stm32_diagnostic_agent.rag.reranker import CohereReranker, RerankError, SiliconFlowReranker
from stm32_diagnostic_agent.rag.result_control import RerankedRetriever
from stm32_diagnostic_agent.rag.retrieval import VectorRetriever
from stm32_diagnostic_agent.rag.settings import load_rag_settings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


def main(argv: Sequence[str] | None = None) -> int:
    """按配置打开现有库，打印原排名、重排顺序、最终块与处理状态。"""
    parser = argparse.ArgumentParser(description="对比 RRF 与 Rerank 排名")
    parser.add_argument("query")
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--chip-model")
    parser.add_argument("--file-type")
    parser.add_argument("--source")
    args = parser.parse_args(argv)
    conditions = {
        field: getattr(args, field) for field in ("chip_model", "file_type", "source")
        if getattr(args, field) is not None
    }
    try:
        controls, provider = load_rerank_settings(enabled=args.rerank)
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
            output = RerankedRetriever(hybrid, controls, reranker).search(args.query, metadata_filter=conditions)
    except (ConfigurationError, RerankError, VectorStoreError, EmbeddingError, ValueError) as error:
        print(f"检索或重排序失败：{error}")
        return 1
    print(json.dumps(asdict(output), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
