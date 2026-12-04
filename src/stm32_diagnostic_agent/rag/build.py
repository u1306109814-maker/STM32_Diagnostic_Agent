"""真实 Embedding/建库验证入口；显式运行才调用 API，复用第 4.1 步加载及切分。"""

import argparse
import json
from collections.abc import Sequence

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag import ChunkingConfig, DocumentChunker, DocumentLoadError, KnowledgeLoader
from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient, EmbeddingError
from stm32_diagnostic_agent.rag.settings import load_rag_settings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


def main(argv: Sequence[str] | None = None) -> int:
    """执行 check（单条真实向量）或 build（完整知识快照同步）；成功返回 0，失败返回 1。

    可能产生 Embedding 费用。build 将 Collection 同步为指定目录的完整快照，
    会删除已移除文件的旧块，不影响其他 Collection；不执行任何相似度查询。
    """
    parser = argparse.ArgumentParser(description="真实 Embedding 和 Chroma 建库检查")
    parser.add_argument("action", choices=["check", "build"])
    parser.add_argument("--knowledge-dir", default="data/knowledge")
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument("--chip-model")
    args = parser.parse_args(argv)
    try:
        embedding_settings, storage_settings = load_rag_settings()
        embeddings = EmbeddingClient(embedding_settings)
        if args.action == "check":
            vectors = embeddings.embed_documents(["模拟文本：STM32 文档向量连通性检查。"])
            print(f"Embedding 检查成功：文本数量 1，向量维度 {len(vectors[0])}。")
            return 0
        loader = KnowledgeLoader(args.knowledge_dir, chip_model=args.chip_model)
        chunks = DocumentChunker(ChunkingConfig(
            chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap,
        )).split_documents(loader.load_directory())
        index = ChromaIndex(storage_settings, embeddings, embedding_settings, expected_dimension=embedding_settings.dimension)
        result = index.sync_documents(chunks)
        reloaded = ChromaIndex(storage_settings, embeddings, embedding_settings, expected_dimension=embedding_settings.dimension)
        if reloaded.count() != result["count"]:
            raise VectorStoreError("重新加载后的记录数不一致，请检查持久化状态")
        print(json.dumps({
            "chunk_count": len(chunks), **result,
            "reloaded_count": reloaded.count(),
            "persist_directory": reloaded.info()["persist_directory"],
            "collection": storage_settings.collection_name,
        }, ensure_ascii=False, sort_keys=True))
        return 0
    except (ConfigurationError, DocumentLoadError, EmbeddingError, VectorStoreError, ValueError) as error:
        print(f"向量化或建库检查失败：{error}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
