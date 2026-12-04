"""编排两路检索并按 Chunk ID 执行加权 RRF。"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from stm32_diagnostic_agent.rag.keyword import BM25Retriever
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult, VectorRetriever, validate_search

Mode = Literal["vector", "keyword", "hybrid"]


class RRFConfig(BaseModel):
    """融合常数、路权重及候选数量，独立于最终 Top K。"""

    model_config = ConfigDict(frozen=True, strict=True)
    constant: int = Field(default=60, ge=0)
    vector_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    keyword_weight: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    vector_candidates: int = Field(default=20, gt=0)
    keyword_candidates: int = Field(default=20, gt=0)

    @model_validator(mode="after")
    def validate_weights(self) -> "RRFConfig":
        """要求至少一路有正权重。"""
        if self.vector_weight == self.keyword_weight == 0:
            raise ValueError("至少一路权重必须大于零")
        return self


@dataclass(frozen=True)
class RankedScore:
    """单路的 1 基排名、原始分数及其类型。"""

    rank: int
    score: float
    score_type: str


@dataclass(frozen=True)
class FusedResult(RetrievalResult):
    """融合命中，score 为 RRF 分数，未召回的路对应 None。"""

    score_type: Literal["rrf"] = field(default="rrf", init=False)
    vector: RankedScore | None = None
    keyword: RankedScore | None = None


class HybridRetriever:
    """通过现有向量及关键词检索器提供单路和融合查询。"""

    def __init__(
        self, vector: VectorRetriever, keyword: BM25Retriever, config: RRFConfig | None = None,
    ) -> None:
        """保存两路检索器和可选融合配置。"""
        self.vector = vector
        self.keyword = keyword
        self.config = config if config is not None else RRFConfig()

    def search(
        self, query: str, *, mode: Mode = "hybrid", top_k: int = 5,
        metadata_filter: Mapping[str, str] | None = None,
    ) -> list[RetrievalResult]:
        """执行指定模式，返回至多 Top K 条，检索异常向调用方传播。"""
        validate_search(query, top_k, metadata_filter)
        if mode == "vector":
            return self.vector.search(query, top_k=top_k, metadata_filter=metadata_filter)
        if mode == "keyword":
            return self.keyword.search(query, top_k=top_k, metadata_filter=metadata_filter)
        if mode != "hybrid":
            raise ValueError("mode 必须是 vector、keyword 或 hybrid")
        vector = self.vector.search(query, top_k=self.config.vector_candidates, metadata_filter=metadata_filter)
        keyword = self.keyword.search(query, top_k=self.config.keyword_candidates, metadata_filter=metadata_filter)
        return self._fuse(vector, keyword, top_k)

    def compare(
        self, query: str, *, top_k: int = 5, metadata_filter: Mapping[str, str] | None = None,
    ) -> dict[str, list[RetrievalResult]]:
        """各执行一次查询，用同一批结果展示两路排名及融合结果。"""
        validate_search(query, top_k, metadata_filter)
        vector = self.vector.search(query, top_k=max(top_k, self.config.vector_candidates), metadata_filter=metadata_filter)
        keyword = self.keyword.search(query, top_k=max(top_k, self.config.keyword_candidates), metadata_filter=metadata_filter)
        return {"vector": vector[:top_k], "keyword": keyword[:top_k], "hybrid": self._fuse(vector, keyword, top_k)}

    def _fuse(
        self, vector: Sequence[RetrievalResult], keyword: Sequence[RetrievalResult], top_k: int,
    ) -> list[FusedResult]:
        """分别限制候选数量，按每路第一次出现的排名和权重计算 RRF。"""
        documents = {}
        ranks = {}
        for route, results, limit in (
            ("vector", vector, self.config.vector_candidates),
            ("keyword", keyword, self.config.keyword_candidates),
        ):
            for rank, hit in enumerate(results[:limit], start=1):
                documents.setdefault(hit.chunk_id, hit)
                ranks.setdefault(hit.chunk_id, {}).setdefault(route, RankedScore(rank, hit.score, hit.score_type))
        fused = []
        for chunk_id, hit in documents.items():
            scores = ranks[chunk_id]
            score = sum(
                weight / (self.config.constant + scores[route].rank)
                for route, weight in (("vector", self.config.vector_weight), ("keyword", self.config.keyword_weight))
                if route in scores
            )
            if score > 0:
                fused.append(FusedResult(chunk_id, hit.text, score, hit.metadata, **scores))
        return sorted(fused, key=lambda hit: (-hit.score, hit.chunk_id))[:top_k]
