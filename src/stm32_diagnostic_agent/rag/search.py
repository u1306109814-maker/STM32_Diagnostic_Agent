"""独立向量检索入口，使用现有持久化库并向量化命令行查询。"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient, EmbeddingError
from stm32_diagnostic_agent.rag.retrieval import VectorRetriever
from stm32_diagnostic_agent.rag.settings import load_rag_settings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


def main(argv: Sequence[str] | None = None) -> int:
    """解析查询参数并打印命中与来源 Metadata，操作失败返回 1。"""
    parser = argparse.ArgumentParser(description="搜索现有 Chroma 知识库")
    parser.add_argument("query", help="查询文本")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--score-threshold", type=float, help="最大平方 L2 距离，包含边界")
    parser.add_argument("--chip-model")
    parser.add_argument("--file-type")
    parser.add_argument("--source", help="知识根目录相对路径，以 / 分隔")
    args = parser.parse_args(argv)
    conditions = {
        field: getattr(args, field) for field in ("chip_model", "file_type", "source")
        if getattr(args, field) is not None
    }
    try:
        settings, storage = load_rag_settings()
        index = ChromaIndex(
            storage, EmbeddingClient(settings), settings,
            expected_dimension=settings.dimension, create_if_missing=False,
        )
        results = VectorRetriever(index).search(
            args.query, top_k=args.top_k, score_threshold=args.score_threshold, metadata_filter=conditions,
        )
    except (ConfigurationError, EmbeddingError, VectorStoreError, ValueError) as error:
        print(f"检索失败：{error}")
        return 1
    print(f"命中数量：{len(results)}")
    for result in results:
        print(json.dumps(asdict(result), ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
