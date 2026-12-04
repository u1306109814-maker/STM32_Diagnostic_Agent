"""独立离线文档加载与切分入口；打印块数、正文和 Metadata，不访问模型或数据库。"""

import argparse
import json
from collections.abc import Sequence

from stm32_diagnostic_agent.rag import ChunkingConfig, DocumentChunker, DocumentLoadError, KnowledgeLoader


def main(argv: Sequence[str] | None = None) -> int:
    """解析路径及切分参数并展示文本块；可传参数列表用于测试，成功返回 0，失败返回 1。"""
    parser = argparse.ArgumentParser(description="离线查看 RAG 文档块、内容及 Metadata")
    parser.add_argument("--knowledge-dir", default="data/knowledge", help="知识根目录")
    parser.add_argument("--file", help="可选：相对知识根目录的单个文件")
    parser.add_argument("--chunk-size", type=int, default=800, help="最大字符数")
    parser.add_argument("--chunk-overlap", type=int, default=120, help="目标重叠字符数")
    parser.add_argument("--chip-model", help="调用方显式指定的芯片型号；缺省为未知")
    args = parser.parse_args(argv)
    try:
        config = ChunkingConfig(chunk_size=args.chunk_size, chunk_overlap=args.chunk_overlap)
        loader = KnowledgeLoader(args.knowledge_dir, chip_model=args.chip_model)
        documents = loader.load_file(args.file) if args.file else loader.load_directory()
        chunks = DocumentChunker(config).split_documents(documents)
    except (DocumentLoadError, ValueError) as error:
        print(f"文档处理失败：{error}")
        return 1
    print(f"原文单元：{len(documents)}；文本块数量：{len(chunks)}")
    for chunk in chunks:
        print(f"\nID：{chunk.id}")
        print(json.dumps(chunk.metadata, ensure_ascii=False, sort_keys=True))
        print(chunk.page_content)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
