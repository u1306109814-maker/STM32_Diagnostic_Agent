"""复用混合检索，执行重排序、阈值、精确去重和整块字符预算。"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from stm32_diagnostic_agent.exceptions import ErrorKind
from stm32_diagnostic_agent.rag.hybrid import HybridRetriever, Mode, RankedScore
from stm32_diagnostic_agent.rag.rerank_settings import ResultControls
from stm32_diagnostic_agent.rag.reranker import RerankError, RerankScore, Reranker
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult


@dataclass(frozen=True)
class RankedChunk:
    """持有原检索结果及阶段名次，原来的 score 保留 RRF 含义。"""

    hit: RetrievalResult
    retrieval_rank: int
    rerank: RankedScore | None = None
    equivalent_hits: tuple[RetrievalResult, ...] = ()


@dataclass(frozen=True)
class ControlledResults:
    """同时记录原候选、重排顺序、最终选中块及降级状态。"""

    before: list[RankedChunk]
    ranked: list[RankedChunk]
    results: list[RankedChunk]
    used_chars: int
    status: Literal["applied", "disabled", "empty", "fallback"]
    error_code: str | None = None
    error_message: str | None = None
    error_kind: ErrorKind | None = None
    error_status_code: int | None = None


def _validate_scores(rows: Sequence[RerankScore], count: int) -> dict[int, float]:
    """绑定每条结果到唯一合法的候选索引，并要求覆盖全部候选。"""
    scores = {}
    for row in rows:
        if (type(row.index) is not int or not 0 <= row.index < count or row.index in scores
                or type(row.score) not in (float, int) or not 0 <= row.score <= 1
                or not math.isfinite(row.score)):
            raise RerankError("重排序返回无效索引、重复索引或异常分数", code="invalid_response")
        scores[row.index] = float(row.score)
    if len(scores) != count:
        raise RerankError("重排序响应缺少候选结果", code="invalid_response")
    return scores


class RerankedRetriever:
    """调用一次现有 HybridRetriever，并对结果施加独立控制。"""

    def __init__(
        self, retriever: HybridRetriever, controls: ResultControls, reranker: Reranker | None = None,
    ) -> None:
        """保存检索器与控制配置，启用时要求供应商适配器。"""
        if controls.enabled and reranker is None:
            raise ValueError("启用 Rerank 时必须提供 Reranker")
        self.retriever = retriever
        self.controls = controls
        self.reranker = reranker

    def search(
        self, query: str, *, metadata_filter: Mapping[str, str] | None = None, mode: Mode = "hybrid",
    ) -> ControlledResults:
        """召回并择优保留整块。仅 RerankError 可触发显式 RRF 降级。"""
        options = {"top_k": self.controls.candidate_k, "metadata_filter": metadata_filter}
        if mode != "hybrid":
            options["mode"] = mode
        hits = self.retriever.search(query, **options)
        before = [RankedChunk(hit, rank) for rank, hit in enumerate(hits, 1)]
        if not before:
            return ControlledResults([], [], [], 0, "empty")
        ranked = before
        status = "disabled"
        fallback = None
        if self.controls.enabled and self.reranker is not None:
            try:
                rows = self.reranker.rerank(query.strip(), [item.hit.text for item in before])
                scores = _validate_scores(rows, len(before))
                order = sorted(scores, key=lambda index: (-scores[index], index))
                ranked = [
                    replace(before[index], rerank=RankedScore(rank, scores[index], self.reranker.score_type))
                    for rank, index in enumerate(order, 1)
                ]
                status = "applied"
            except RerankError as error:
                if self.controls.on_error == "raise":
                    raise
                status = "fallback"
                fallback = error
        selected = []
        seen = set()
        used_chars = 0
        for item in ranked:
            threshold = self.controls.score_threshold
            if item.rerank is not None and threshold is not None and item.rerank.score < threshold:
                continue
            text = item.hit.text
            if self.controls.deduplicate and text in seen:
                continue
            if used_chars + len(text) > self.controls.max_chars:
                continue
            selected.append(item)
            seen.add(text)
            used_chars += len(text)
            if len(selected) == self.controls.top_k:
                break
        if self.controls.deduplicate:
            selected = [
                replace(item, equivalent_hits=tuple(
                    other.hit for other in ranked
                    if other.hit.chunk_id != item.hit.chunk_id and other.hit.text == item.hit.text
                    and (other.rerank is None or self.controls.score_threshold is None
                         or other.rerank.score >= self.controls.score_threshold)
                )) for item in selected
            ]
        if fallback is not None:
            return ControlledResults(
                before, ranked, selected, used_chars, status, fallback.code, str(fallback),
                fallback.kind, fallback.status_code,
            )
        return ControlledResults(before, ranked, selected, used_chars, status)
