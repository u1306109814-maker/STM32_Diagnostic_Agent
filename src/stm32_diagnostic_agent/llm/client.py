"""封装 ChatOpenAI 创建及同步请求；依赖已校验配置，统一生成安全错误。"""

import logging
from collections.abc import Sequence

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError

from stm32_diagnostic_agent.config import LLMSettings
from stm32_diagnostic_agent.exceptions import LLMError

logger = logging.getLogger(__name__)


def create_chat_model(settings: LLMSettings) -> ChatOpenAI:
    """根据已校验配置返回 ChatOpenAI；不发送请求，创建失败时抛出安全 LLMError。"""
    try:
        return ChatOpenAI(
            api_key=settings.api_key,
            base_url=str(settings.base_url),
            model=settings.model,
            timeout=settings.timeout,
            max_retries=0,
            temperature=None,
            use_responses_api=False,
        )
    except Exception:
        # SDK 构造异常可能包含配置值；不记录原异常及 traceback。
        logger.error("LLM 客户端创建失败（client_init）")
        raise LLMError("LLM 客户端创建失败，请检查配置和依赖", code="client_init") from None


class LLMClient:
    """持有一个 ChatOpenAI 实例；不自动维护消息历史，不自动重试。"""

    def __init__(self, settings: LLMSettings) -> None:
        """接收已校验配置并创建模型；不连接设备或发送模型请求。"""
        self._model = create_chat_model(settings)

    def invoke(self, messages: Sequence[BaseMessage]) -> AIMessage:
        """同步发送非空消息序列，原样返回完整 AIMessage。

        支持 SystemMessage、HumanMessage 等 BaseMessage 实例。无效输入抛出
        ValueError；请求超时、网络、服务商或解析错误统一转为带 code 的 LLMError。
        """
        if not messages or not all(isinstance(message, BaseMessage) for message in messages):
            raise ValueError("messages 必须是非空的 BaseMessage 序列")
        try:
            response = self._model.invoke(list(messages))
        except (APITimeoutError, httpx.TimeoutException):
            code, message = "timeout", "LLM 请求超时，请检查网络或调整 LLM_TIMEOUT"
        except (APIConnectionError, httpx.TransportError):
            code, message = "connection", "LLM 连接失败，请检查网络和 LLM_BASE_URL"
        except APIStatusError as error:
            if error.status_code in (401, 403):
                code, message = "authentication", "LLM 身份验证或访问权限失败，请检查密钥及模型权限"
            elif error.status_code == 429:
                code, message = "rate_limit", "LLM 请求受到限流或额度限制，请检查供应商账户"
            else:
                code, message = "api_status", "LLM 服务返回错误，请检查模型、请求及服务状态"
        except (APIError, httpx.HTTPError):
            code, message = "api_error", "LLM 请求失败，请检查服务配置"
        except Exception:
            # 外部 SDK 边界还可能抛出响应解析错误，统一隔离可能含敏感内容的原文。
            code, message = "unexpected", "LLM 调用或响应解析失败，请检查服务协议兼容性"
        else:
            if isinstance(response, AIMessage):
                return response
            code, message = "invalid_response", "LLM 返回类型错误，预期为 AIMessage"

        logger.error("LLM 调用失败（%s）", code)
        raise LLMError(message, code=code) from None
