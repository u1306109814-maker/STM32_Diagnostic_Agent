"""兼容 OpenAI Embeddings 协议的同步向量接口；不调用聊天模型或执行检索。"""

import logging
import math

import httpx
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from stm32_diagnostic_agent.rag.settings import EmbeddingSettings

logger = logging.getLogger(__name__)


class EmbeddingError(RuntimeError):
    """安全的 Embedding 错误，code 区分超时、网络、API 与响应格式。"""

    def __init__(self, message: str, *, code: str) -> None:
        """构造不含原始 SDK 响应或密钥的异常，保存分类码。"""
        super().__init__(message)
        self.code = code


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
    """LangChain Embeddings 实现；以配置大小同步批处理，不自动重试或下载分词模型。"""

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
        try:
            vectors = self._model.embed_documents(texts)
        except (APITimeoutError, httpx.TimeoutException):
            code, message = "timeout", "Embedding 请求超时，请检查网络或 EMBEDDING_TIMEOUT"
        except (APIConnectionError, httpx.TransportError):
            code, message = "connection", "Embedding 连接失败，请检查网络和 EMBEDDING_BASE_URL"
        except APIStatusError as error:
            code = "authentication" if error.status_code in (401, 403) else ("rate_limit" if error.status_code == 429 else "api_status")
            message = "Embedding 服务拒绝请求，请检查凭据、权限、额度或模型配置"
        except (APIError, httpx.HTTPError):
            code, message = "api_error", "Embedding API 请求失败"
        except Exception:
            code, message = "unexpected", "Embedding 调用或响应解析失败，请检查协议兼容性"
        else:
            validate_vectors(vectors, len(texts), self.settings.dimension)
            return vectors
        logger.error("Embedding 调用失败（%s）", code)
        raise EmbeddingError(message, code=code) from None

    def embed_query(self, text: str) -> list[float]:
        """满足 LangChain 标准接口，返回单条文本向量；本接口不执行数据库检索。"""
        return self.embed_documents([text])[0]
