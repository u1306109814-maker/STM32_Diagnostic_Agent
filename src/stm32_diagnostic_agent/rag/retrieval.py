"""向量检索流程、精确 Metadata 条件及统一返回结构。"""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Literal

from stm32_diagnostic_agent.exceptions import BudgetExceeded
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex

FILTER_FIELDS = frozenset({"chip_model", "file_type", "source"})


def validate_search(
    query: str, top_k: int, metadata_filter: Mapping[str, str] | None,
) -> None:
    """校验两路共享的查询、数量与精确等值过滤条件，非法参数抛 ValueError。"""
    if not isinstance(query, str) or not query.strip():
        raise ValueError("查询文本不能为空")
    if type(top_k) is not int or top_k <= 0:
        raise ValueError("Top K 必须为正整数")
    if metadata_filter is not None and (
        not isinstance(metadata_filter, Mapping)
        or any(field not in FILTER_FIELDS or not isinstance(value, str) or not value.strip()
               for field, value in metadata_filter.items())
    ):
        raise ValueError("过滤条件须为 chip_model、file_type 或 source 的非空字符串等值条件")


@dataclass(frozen=True)
class RetrievalResult:
    """单条命中，保留块 ID、原文、完整 Metadata 和显式分数类型。"""

    chunk_id: str
    text: str
    score: float
    metadata: dict
    score_type: Literal["squared_l2_distance", "bm25_plus", "rrf"] = "squared_l2_distance"


class VectorRetriever:
    """复用索引的 Embedding 和现有 Collection，每次只向量化查询文本。"""

    def __init__(self, index: ChromaIndex) -> None:
        """接收已打开且通过兼容性校验的索引。"""
        self.index = index

    def search(
        self, query: str, *, top_k: int = 5, score_threshold: float | None = None,
        metadata_filter: Mapping[str, str] | None = None,
    ) -> list[RetrievalResult]:
        """返回至多 top_k 条命中，距离升序。阈值为包含边界的最大平方 L2 距离。

        Metadata 条件精确匹配并取交集，先限制候选再做向量检索。
        空库或无候选返回空列表。非法输入抛 ValueError。
        """
        validate_search(query, top_k, metadata_filter)
        if score_threshold is not None and (
            type(score_threshold) not in (int, float)
            or (isinstance(score_threshold, float) and not math.isfinite(score_threshold))
            or score_threshold < 0
        ):
            raise ValueError("距离阈值必须是有限非负数")
        count = self.index.count()
        if count == 0:
            return []
        ids = self.index.filter_chunk_ids(dict(metadata_filter)) if metadata_filter else None
        if ids == []:
            return []
        try:
            vector = self.index.embeddings.embed_query(query.strip())
        except (EmbeddingError, BudgetExceeded):
            raise
        except Exception:
            raise EmbeddingError("查询文本向量化失败", code="unexpected") from None

        limit = min(top_k, count if ids is None else len(ids))
        hits = self.index.query_vector(vector, top_k=limit, ids=ids)
        return [
            RetrievalResult(chunk_id=doc.id, text=doc.page_content, score=distance, metadata=doc.metadata)
            for doc, distance in sorted(hits, key=lambda hit: hit[1])
            if score_threshold is None or distance <= score_threshold
        ]
