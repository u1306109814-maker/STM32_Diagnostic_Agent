"""按页、Markdown 章节或代码分隔符切分原文，生成可追溯 Metadata 与稳定块 ID。"""

import hashlib
import json
from collections.abc import Sequence

from langchain_core.documents import Document
from langchain_text_splitters import Language, RecursiveCharacterTextSplitter
from markdown_it import MarkdownIt
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ChunkingConfig(BaseModel):
    """以 Python 字符数计量的切分配置；重叠目标须小于块大小。"""

    model_config = ConfigDict(frozen=True)
    chunk_size: int = Field(default=800, gt=0, strict=True)
    chunk_overlap: int = Field(default=120, ge=0, strict=True)

    @model_validator(mode="after")
    def validate_overlap(self) -> "ChunkingConfig":
        """校验重叠小于块大小，返回配置自身；无效组合抛出校验异常。"""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap 必须小于 chunk_size")
        return self


def _markdown_sections(text: str) -> list[tuple[int, int, list[str]]]:
    """用 CommonMark 标题位置生成原文区间及章节路径，保留标题、缩进和代码围栏。

    参数为完整 Markdown 文本，返回半开字符区间和实际标题路径；无标题时路径为空。
    """
    offsets = [0] + [index + 1 for index, character in enumerate(text) if character == "\n"]
    tokens = MarkdownIt("commonmark").parse(text)
    headings = [
        (offsets[token.map[0]], int(token.tag[1:]), tokens[index + 1].content)
        for index, token in enumerate(tokens) if token.type == "heading_open"
    ]
    sections = []
    start = 0
    hierarchy: list[tuple[int, str]] = []
    for position, level, title in headings:
        if position > start:
            sections.append((start, position, [value for _, value in hierarchy]))
        hierarchy = [(rank, value) for rank, value in hierarchy if rank < level]
        hierarchy.append((level, title))
        start = position
    if start < len(text):
        sections.append((start, len(text), [value for _, value in hierarchy]))
    return sections


class DocumentChunker:
    """将 KnowledgeLoader 的原文单元转为带稳定 ID 的 Document 文本块。"""

    def __init__(self, config: ChunkingConfig | None = None) -> None:
        """保存已校验的字符切分配置；缺省使用 800 字符、120 字符目标重叠。"""
        self.config = config if config is not None else ChunkingConfig()

    def split_documents(self, documents: Sequence[Document]) -> list[Document]:
        """切分加载器返回的原文列表，不修改输入；返回含 id 和 Metadata 的新块列表。

        不跨 PDF 页或 Markdown 章节重叠。递归语义分隔的重叠是目标上限，
        不保证每对相邻块均达到该长度；代码行号从 1 开始且含首尾行。
        """
        chunks = []
        indices = {}
        seen_units = set()
        for document in documents:
            file_key = tuple(document.metadata[key] for key in ("source", "document_sha256", "chip_model", "chip_model_source"))
            unit_key = (*file_key, document.metadata["page"])
            if unit_key in seen_units:
                continue
            seen_units.add(unit_key)
            text = document.page_content
            file_type = document.metadata["file_type"]
            code = file_type in {"c", "h"}
            options = dict(
                chunk_size=self.config.chunk_size, chunk_overlap=self.config.chunk_overlap,
                add_start_index=True, strip_whitespace=False, keep_separator=True,
            )
            splitter = RecursiveCharacterTextSplitter.from_language(Language.C, **options) if code else RecursiveCharacterTextSplitter(
                separators=["\n\n", "\n", "。", "；", "，", ". ", " ", ""], **options,
            )
            sections = _markdown_sections(text) if file_type == "markdown" else [(0, len(text), [])]
            source = document.metadata["source"]
            for section_start, section_end, titles in sections:
                for piece in splitter.create_documents([text[section_start:section_end]]):
                    if not piece.page_content.strip():
                        continue
                    start = section_start + piece.metadata["start_index"]
                    end = start + len(piece.page_content)
                    if start < section_start or text[start:end] != piece.page_content:
                        raise ValueError(f"{source}：切分器未能定位原文，不能生成可靠的位置 Metadata")
                    index = indices.get(file_key, 0)
                    metadata = {
                        **document.metadata,
                        "chunk_index": index,
                        "char_start": start,
                        "char_end": end,
                        "section_title": titles[-1] if titles else None,
                        "section_path": titles,
                        "start_line": text.count("\n", 0, start) + 1 if code else None,
                        "end_line": text.count("\n", 0, end - 1) + 1 if code else None,
                        "chunk_size": self.config.chunk_size,
                        "chunk_overlap": self.config.chunk_overlap,
                        "pipeline_version": "rag-v1",
                    }
                    # 排除 PDF 生成时间等不参与内容身份的附带 Metadata；不使用随机数或绝对路径。
                    identity = {key: metadata[key] for key in (
                        "source", "file_type", "document_sha256", "chip_model", "chip_model_source",
                        "page", "chunk_index", "char_start", "char_end", "section_path",
                        "chunk_size", "chunk_overlap", "pipeline_version",
                    )}
                    identity["text"] = piece.page_content
                    chunk_id = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()
                    metadata["chunk_id"] = chunk_id
                    chunks.append(Document(id=chunk_id, page_content=piece.page_content, metadata=metadata))
                    indices[file_key] = index + 1
        return chunks
