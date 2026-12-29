"""将最终块组装为有字符上限的参考资料，并建立请求内来源映射。"""

import json
from collections.abc import Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

from stm32_diagnostic_agent.rag.result_control import RankedChunk

_LOCATION_FIELDS = ("source", "file_type", "chip_model", "page", "section_path", "start_line", "end_line")


@dataclass(frozen=True)
class SourceReference:
    """程序维护的来源映射，保留原 Chunk ID 和完整 Metadata。"""

    reference_id: str
    chunk_id: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class BuiltContext:
    """保存传入模型的参考资料 JSON、编号映射与实际字符统计。"""

    text: str
    sources: dict[str, SourceReference]
    body_chars: int
    context_chars: int
    omitted_chunk_ids: tuple[str, ...]


class ContextBuilder:
    """在第 4.5 步正文预算之后，对组装后的参考资料再施加字符上限。"""

    def __init__(self, max_context_chars: int = 6000) -> None:
        """保存覆盖正文、Metadata、JSON 转义与分隔字符的上限。"""
        if type(max_context_chars) is not int or max_context_chars < 2:
            raise ValueError("组装后参考资料上限至少为 2 个字符")
        self.max_context_chars = max_context_chars

    def build(self, chunks: Sequence[RankedChunk]) -> BuiltContext:
        """依序加入整块，跳过放不下的块，仅为实际加入的块连续编号。"""
        rows = []
        sources = {}
        omitted = []
        body_chars = 0
        context_chars = 2  # JSON 数组括号
        for chunk in chunks:
            hit = chunk.hit
            label = f"S{len(rows) + 1}"
            location = {key: hit.metadata[key] for key in _LOCATION_FIELDS if hit.metadata.get(key) is not None}
            payload = {"id": label, "text": hit.text, "location": location}
            if chunk.equivalent_hits:
                payload["equivalent_locations"] = [
                    {key: other.metadata[key] for key in _LOCATION_FIELDS if other.metadata.get(key) is not None}
                    for other in chunk.equivalent_hits
                ]
            row = json.dumps(
                payload,
                ensure_ascii=False, separators=(",", ":"),
            )
            added = len(row) + bool(rows)
            if context_chars + added > self.max_context_chars:
                omitted.append(hit.chunk_id)
                continue
            rows.append(row)
            metadata = deepcopy(hit.metadata)
            if chunk.equivalent_hits:
                metadata["equivalent_sources"] = [
                    {"chunk_id": other.chunk_id, "metadata": deepcopy(other.metadata)}
                    for other in chunk.equivalent_hits
                ]
            sources[label] = SourceReference(label, hit.chunk_id, metadata)
            body_chars += len(hit.text)
            context_chars += added
        return BuiltContext("[" + ",".join(rows) + "]", sources, body_chars, context_chars, tuple(omitted))
