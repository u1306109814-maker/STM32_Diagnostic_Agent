"""兼容 OpenAI Embeddings 协议的同步向量接口；不调用聊天模型或执行检索。"""

import logging
import math

import httpx
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langsmith import tracing_context
from openai import APIError, APIStatusError

from stm32_diagnostic_agent.exceptions import BudgetExceeded, ErrorKind, RequestError
from stm32_diagnostic_agent.context import redact_external_text
from stm32_diagnostic_agent.execution import request_failure, request_with_retry
from stm32_diagnostic_agent.rag.settings import EmbeddingSettings

logger = logging.getLogger(__name__)


class EmbeddingError(RequestError):
    """Embedding 错误，保留原 code 和统一错误分类。"""


def validate_vectors(vectors: list[list[float]], count: int, dimension: int | None = None) -> int:
    """校验外部向量数量、有限数值和维度一致性，返回实际维度；不输出向量正文。"""
    if not vectors or len(vectors) != count:
        raise EmbeddingError("Embedding 返回的向量数量不正确", code="invalid_response")
    try:
        actual = len(vectors[0])
        shape_valid = actual > 0 and all(len(row) == actual for row in vectors)
    except (TypeError, IndexError, KeyError):
        shape_valid = False
    if not shape_valid:
        raise EmbeddingError("Embedding 返回了空向量或不一致的维度", code="invalid_response")
    try:
        valid = all(not isinstance(value, bool) and math.isfinite(value) for row in vectors for value in row)
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise EmbeddingError("Embedding 返回了非有限数值", code="invalid_response")
    if dimension is not None and actual != dimension:
        raise EmbeddingError("Embedding 向量维度与配置或索引不兼容", code="dimension")
    return actual


class EmbeddingClient(Embeddings):
    """使用 LangChain 同步向量化，在 Agent 任务内按 HTTP 批次重试。"""

    def __init__(self, settings: EmbeddingSettings) -> None:
        """按独立设置创建 OpenAIEmbeddings，不发送请求；创建失败抛出安全异常。"""
        self.settings = settings
        try:
            self._model = OpenAIEmbeddings(
                api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
                request_timeout=settings.timeout, chunk_size=settings.batch_size, max_retries=0,
                check_embedding_ctx_length=False, model_kwargs={"encoding_format": "float"},
            )
        except Exception:
            logger.error("Embedding 客户端创建失败（client_init）")
            raise EmbeddingError("Embedding 客户端创建失败，请检查配置和依赖", code="client_init") from None

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """返回输入文本的对应向量；空列表不调用 API，异常只保留安全分类。"""
        if not texts:
            return []
        if not isinstance(texts, list) or any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Embedding 输入必须是非空文本列表")
        vectors = []
        dimension = self.settings.dimension
        for start in range(0, len(texts), self.settings.batch_size):
            batch = [redact_external_text(text) for text in texts[start:start + self.settings.batch_size]]
            rows = self._embed_batch(batch)
            dimension = validate_vectors(rows, len(batch), dimension)
            vectors.extend(rows)
        return vectors

    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """单次 SDK 批次失败时，只允许重试该批次。"""
        def request(timeout: float | None) -> list[list[float]]:
            """转发已有请求超时与当前任务预算中的较小值。"""
            return self._model.embed_documents(batch, **({"timeout": timeout} if timeout is not None else {}))

        try:
            with tracing_context(enabled=False, parent=False):
                return request_with_retry("embedding", self.settings.timeout, request)
        except BudgetExceeded:
            raise
        except Exception as error:
            failure = request_failure(error)
            kind = failure.kind
            if kind in (ErrorKind.AUTHENTICATION, ErrorKind.PERMISSION):
                code = "authentication"
            elif kind == ErrorKind.NETWORK:
                code = "connection"
            elif kind in (ErrorKind.TIMEOUT, ErrorKind.RATE_LIMIT):
                code = kind.value
            elif isinstance(error, APIStatusError):
                code = "api_status"
            elif isinstance(error, (APIError, httpx.HTTPError)):
                code = "api_error"
            else:
                code = "unexpected"
            logger.error("Embedding 调用失败（%s/%s）", code, kind)
            raise EmbeddingError(
                "Embedding 请求失败，请按错误分类检查配置、请求及服务状态", code=code, kind=kind,
                original_type=type(error).__name__, status_code=failure.status_code,
            ) from None

    def embed_query(self, text: str) -> list[float]:
        """满足 LangChain 标准接口，返回单条文本向量；本接口不执行数据库检索。"""
        return self.embed_documents([text])[0]
