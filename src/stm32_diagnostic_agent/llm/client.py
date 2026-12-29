"""封装 ChatOpenAI 创建及同步请求；依赖已校验配置，统一生成安全错误。"""

import json
import logging
from collections.abc import Callable, Sequence
from typing import Literal, TypeVar

import httpx
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langsmith import tracing_context
from openai import (
    APIError,
    APIStatusError,
    ContentFilterFinishReasonError,
    LengthFinishReasonError,
)
from pydantic import BaseModel

from stm32_diagnostic_agent.config import LLMSettings
from stm32_diagnostic_agent.context import ContextBuilder
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ErrorKind, LLMError
from stm32_diagnostic_agent.execution import request_failure, request_with_retry, retry_after_seconds

logger = logging.getLogger(__name__)
StructuredMethod = Literal["json_mode", "function_calling"]
_Schema = TypeVar("_Schema", bound=BaseModel)
_Response = TypeVar("_Response")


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
    """持有一个 ChatOpenAI 实例；在 Agent 任务内共用请求预算。"""

    def __init__(self, settings: LLMSettings, *, context_builder: ContextBuilder | None = None) -> None:
        """接收已校验配置并创建模型；不连接设备或发送模型请求。"""
        self._settings = settings
        self._model = create_chat_model(settings)
        self.context_builder = context_builder or ContextBuilder()

    def invoke(
        self, messages: Sequence[BaseMessage], *, tools: Sequence[BaseTool] | None = None,
    ) -> AIMessage:
        """同步发送非空消息序列，原样返回完整 AIMessage。

        支持 SystemMessage、HumanMessage 等 BaseMessage 实例。无效输入抛出
        ValueError；可选 tools 仅绑定于本次请求，返回的调用请求由调用方处理。
        请求超时、网络、服务商或解析错误统一转为带 code 的 LLMError。
        """
        if not messages or not all(isinstance(message, BaseMessage) for message in messages):
            raise ValueError("messages 必须是非空的 BaseMessage 序列")
        context = self.context_builder.build(messages, tools=tools or ())
        messages = context.messages
        output_limit = self.context_builder.budget.output_reserve
        if output_limit <= 0:
            raise LLMError("没有可用的输出预算", code="context_budget_exceeded")
        logger.debug("context input_tokens=%s counter=%s limit=%s",
                     context.input_tokens, context.counter_mode, context.input_limit)

        def request(timeout: float | None) -> AIMessage:
            """选择本轮模型绑定并传入任务允许的超时时间。"""
            model = self._model.bind_tools(list(tools)) if tools else self._model
            response = model.invoke(list(messages), max_tokens=output_limit,
                                    **({"timeout": timeout} if timeout is not None else {}))
            if not isinstance(response, AIMessage):
                raise LLMError("LLM 返回类型错误，预期为 AIMessage", code="invalid_response")
            return response

        return self._request(request)

    def invoke_structured(
        self, messages: Sequence[BaseMessage], schema: type[_Schema], *, method: StructuredMethod = "json_mode",
        on_response: Callable[[AIMessage], None] | None = None,
    ) -> _Schema:
        """执行一次结构化请求并在本地校验；可在校验前记录实际回复的用量。"""
        if not messages or not all(isinstance(message, BaseMessage) for message in messages):
            raise ValueError("messages 必须是非空的 BaseMessage 序列")
        if method not in ("json_mode", "function_calling"):
            raise ValueError("不支持的结构化输出方式")
        context = self.context_builder.build(messages, schema=schema)
        messages = context.messages
        output_limit = self.context_builder.budget.output_reserve
        if output_limit <= 0:
            raise LLMError("没有可用的输出预算", code="context_budget_exceeded")
        logger.debug("context input_tokens=%s counter=%s limit=%s",
                     context.input_tokens, context.counter_mode, context.input_limit)

        def request(timeout: float | None) -> _Schema:
            """生成结构化结果，拒绝解析失败或已知不完整的响应。"""
            try:
                wrapped = self._model.with_structured_output(
                    schema, method=method, include_raw=True, max_tokens=output_limit,
                    **({"timeout": timeout} if timeout is not None else {}),
                )
                result = wrapped.invoke(list(messages))
            except NotImplementedError as error:
                raise LLMError("模型不支持结构化输出方式", code="structured_unsupported",
                               original_type=type(error).__name__) from None
            except (LengthFinishReasonError, ContentFilterFinishReasonError) as error:
                raise LLMError("模型未完整生成结构化输出", code="structured_invalid",
                               original_type=type(error).__name__) from None
            if not isinstance(result, dict):
                raise LLMError("结构化输出解析或字段校验失败", code="structured_invalid")
            raw = result.get("raw")
            if on_response is not None and isinstance(raw, AIMessage):
                on_response(raw)
            parsing_error = result.get("parsing_error")
            if parsing_error is not None:
                raise LLMError("结构化输出解析或字段校验失败", code="structured_invalid",
                               original_type=type(parsing_error).__name__)
            if isinstance(raw, AIMessage) and raw.response_metadata.get("finish_reason") in ("length", "content_filter"):
                raise LLMError("模型未完整生成结构化输出", code="structured_invalid")
            try:
                # JSON 模式从原文校验，避免接受解析器尝试修复的截断或非标准响应。
                parsed = result.get("parsed")
                if method == "json_mode":
                    if not isinstance(raw, AIMessage) or not isinstance(raw.content, str):
                        raise ValueError
                    parsed = json.loads(raw.content)
                return schema.model_validate(parsed.model_dump() if isinstance(parsed, BaseModel) else parsed)
            except ValueError as error:
                raise LLMError("结构化输出解析或字段校验失败", code="structured_invalid",
                               original_type=type(error).__name__) from None

        return self._request(request, structured=True)

    def _request(self, request: Callable[[float | None], _Response], *, structured: bool = False) -> _Response:
        """复用现有请求异常分类，避免回显底层服务响应。"""
        try:
            # 业务请求禁止自动采集原始消息。显式云端追踪只走受控事件投影。
            with tracing_context(enabled=False, parent=False):
                return request_with_retry("llm", self._settings.timeout, request)
        except BudgetExceeded:
            raise
        except LLMError as error:
            logger.error("LLM 调用失败（%s）", error.code)
            raise
        except Exception as error:
            failure = request_failure(error)
            kind = failure.kind
            if structured and failure.status_code in (400, 422):
                code, kind = "structured_request_rejected", ErrorKind.STRUCTURED_OUTPUT
            elif kind in (ErrorKind.AUTHENTICATION, ErrorKind.PERMISSION):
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
            logger.error("LLM 调用失败（%s/%s）", code, kind)
            raise LLMError(
                "LLM 请求失败，请按错误分类检查配置、请求及服务状态", code=code, kind=kind,
                original_type=type(error).__name__, status_code=failure.status_code,
                retryable=failure.retryable, retry_after_seconds=retry_after_seconds(failure.retry_after),
            ) from None
