"""用现有 Chroma 对比向量、关键词和 RRF 混合检索。"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient, EmbeddingError
from stm32_diagnostic_agent.rag.hybrid import HybridRetriever, RRFConfig
from stm32_diagnostic_agent.rag.keyword import BM25Retriever
from stm32_diagnostic_agent.rag.retrieval import VectorRetriever
from stm32_diagnostic_agent.rag.settings import load_rag_settings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


def main(argv: Sequence[str] | None = None) -> int:
    """运行所选模式并逐条输出 JSON，参数或检索失败时返回非零状态。"""
    parser = argparse.ArgumentParser(description="对比 Chroma 向量、BM25+ 和 RRF 混合检索")
    parser.add_argument("query")
    parser.add_argument("--mode", choices=["all", "vector", "keyword", "hybrid"], default="all")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--chip-model")
    parser.add_argument("--file-type")
    parser.add_argument("--source")
    parser.add_argument("--rrf-k", type=int, default=60)
    for route in ("vector", "keyword"):
        parser.add_argument(f"--{route}-weight", type=float, default=1.0)
        parser.add_argument(f"--{route}-candidates", type=int, default=20)
    args = parser.parse_args(argv)
    conditions = {
        field: getattr(args, field) for field in ("chip_model", "file_type", "source")
        if getattr(args, field) is not None
    }
    try:
        config = RRFConfig(
            constant=args.rrf_k, vector_weight=args.vector_weight, keyword_weight=args.keyword_weight,
            vector_candidates=args.vector_candidates, keyword_candidates=args.keyword_candidates,
        )
        settings, storage = load_rag_settings()
        index = ChromaIndex(
            storage, EmbeddingClient(settings), settings,
            expected_dimension=settings.dimension, create_if_missing=False,
        )
        retriever = HybridRetriever(VectorRetriever(index), BM25Retriever(index), config)
        options = {"top_k": args.top_k, "metadata_filter": conditions}
        if args.mode == "all":
            results = retriever.compare(args.query, **options)
        else:
            results = {args.mode: retriever.search(args.query, mode=args.mode, **options)}
    except (ConfigurationError, EmbeddingError, VectorStoreError, ValueError) as error:
        print(f"检索失败：{error}")
        return 1
    for mode, hits in results.items():
        print(f"{mode} 命中数量：{len(hits)}")
        for hit in hits:
            print(json.dumps(asdict(hit), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
