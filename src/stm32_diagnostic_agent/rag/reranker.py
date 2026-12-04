"""独立 Reranker 协议及 Cohere、硅基流动的文本接口。"""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import httpx

from stm32_diagnostic_agent.rag.rerank_settings import CohereSettings


class RerankError(RuntimeError):
    """可公开报告的重排序错误，code 标记失败类型。"""

    def __init__(self, message: str, *, code: str) -> None:
        """保存安全错误说明和类型。"""
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class RerankScore:
    """用 0 基候选索引关联供应商的原始相关性分。"""

    index: int
    score: float


class Reranker(Protocol):
    """供应商适配器需为每个候选返回一条 [0, 1] 分数，越大越相关。"""

    score_type: str

    def rerank(self, query: str, documents: Sequence[str]) -> Sequence[RerankScore]:
        """批量计算相关性，预期服务异常以 RerankError 报告。"""
        ...


class _HttpReranker:
    """共享两种供应商的请求字段及索引响应解析。"""

    endpoint: str
    provider: str
    score_type: str

    def __init__(self, settings: CohereSettings, client: httpx.Client) -> None:
        """保存独立配置和可复用的 HTTP 客户端。"""
        self.settings = settings
        self.client = client

    def rerank(self, query: str, documents: Sequence[str]) -> list[RerankScore]:
        """提交查询与全部候选正文，提取原始索引及相关性分数。"""
        if not documents:
            return []
        try:
            response = self.client.post(
                f"{str(self.settings.base_url).rstrip('/')}{self.endpoint}",
                headers={"Authorization": f"Bearer {self.settings.api_key.get_secret_value()}"},
                json={"model": self.settings.model, "query": query, "documents": list(documents),
                      "top_n": len(documents)},
                timeout=self.settings.timeout, follow_redirects=False,
            )
            response.raise_for_status()
        except httpx.TimeoutException:
            raise RerankError(f"{self.provider} Rerank 请求超时", code="timeout") from None
        except httpx.HTTPStatusError as error:
            raise RerankError(f"{self.provider} Rerank 返回 HTTP {error.response.status_code}", code="http_status") from None
        except httpx.HTTPError:
            raise RerankError(f"{self.provider} Rerank 请求失败", code="request") from None
        try:
            rows = response.json()["results"]
            if not isinstance(rows, list):
                raise TypeError
            return [RerankScore(row["index"], row["relevance_score"]) for row in rows]
        except (KeyError, TypeError, ValueError):
            raise RerankError(f"{self.provider} Rerank 响应格式错误", code="invalid_response") from None


class CohereReranker(_HttpReranker):
    """使用 Cohere 官方 POST /v2/rerank。"""

    endpoint = "/v2/rerank"
    provider = "Cohere"
    score_type = "cohere_relevance"


class SiliconFlowReranker(_HttpReranker):
    """使用硅基流动官方 POST /v1/rerank。"""

    endpoint = "/v1/rerank"
    provider = "硅基流动"
    score_type = "siliconflow_relevance"
