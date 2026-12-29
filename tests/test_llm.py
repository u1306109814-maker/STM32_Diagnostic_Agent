"""验证客户端参数、完整消息返回和安全异常；Mock 不发送网络请求。"""

import traceback
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from openai import APIConnectionError, APIStatusError, APITimeoutError

from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.llm import LLMClient, create_chat_model
from stm32_diagnostic_agent.llm import client as client_module


def test_client_creation_parameters(monkeypatch, settings):
    """验证四项配置及 Chat Completions、关闭重试参数正确传入构造器。"""
    constructor = Mock()
    monkeypatch.setattr(client_module, "ChatOpenAI", constructor)
    assert create_chat_model(settings) is constructor.return_value
    constructor.assert_called_once_with(
        api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
        timeout=settings.timeout, max_retries=0, temperature=None, use_responses_api=False,
    )


def test_complete_message_identity(monkeypatch, settings):
    """验证输入消息原样传递，返回对象身份及标准工具调用、用量等字段不丢失。"""
    response = AIMessage(
        content="", id="mock-response",
        tool_calls=[{"name": "reserved_tool", "args": {}, "id": "call_mock", "type": "tool_call"}],
        response_metadata={"finish_reason": "tool_calls"},
        usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    )
    model = Mock()
    model.invoke.return_value = response
    monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
    messages = [SystemMessage(content="系统消息"), HumanMessage(content="用户消息")]
    assert LLMClient(settings).invoke(messages) is response
    model.invoke.assert_called_once_with(messages, max_tokens=16_000)


@pytest.mark.parametrize("messages", [[], ["plain text"], [HumanMessage(content="输入"), {}]])
def test_invalid_messages(monkeypatch, settings, messages):
    """验证空序列及非 BaseMessage 元素在调用 SDK 前被拒绝。"""
    model = Mock()
    monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
    with pytest.raises(ValueError, match="BaseMessage"):
        LLMClient(settings).invoke(messages)
    model.invoke.assert_not_called()


@pytest.mark.parametrize("kind", ["init", "timeout", "http_timeout", "connection", "401", "403", "429", "500", "unexpected", "invalid_response"])
def test_error_mapping_and_no_secret_logging(monkeypatch, settings, caplog, kind):
    """模拟包含秘密的底层异常，检查分类及日志、公开 traceback 均不泄露输入。"""
    secret = settings.api_key.get_secret_value()
    request = httpx.Request("POST", "https://mock.invalid/v1/chat/completions")
    model = Mock()
    expected = kind
    if kind == "init":
        monkeypatch.setattr(client_module, "ChatOpenAI", Mock(side_effect=ValueError(secret)))
        expected = "client_init"
    else:
        monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
        if kind == "timeout":
            model.invoke.side_effect = APITimeoutError(request=request)
        elif kind == "http_timeout":
            model.invoke.side_effect = httpx.ReadTimeout(secret, request=request)
            expected = "timeout"
        elif kind == "connection":
            model.invoke.side_effect = APIConnectionError(message=secret, request=request)
        elif kind.isdigit():
            model.invoke.side_effect = APIStatusError(
                secret, response=httpx.Response(int(kind), request=request), body={"error": secret},
            )
            expected = {"401": "authentication", "403": "authentication", "429": "rate_limit", "500": "api_status"}[kind]
        elif kind == "unexpected":
            model.invoke.side_effect = ValueError(secret)
        else:
            model.invoke.return_value = {"content": secret}
    with pytest.raises(LLMError) as caught:
        LLMClient(settings).invoke([HumanMessage(content="测试")])
    assert caught.value.code == expected
    assert secret not in caplog.text
    assert secret not in "".join(traceback.format_exception(caught.value))
    assert expected in caplog.text


def test_real_chatopenai_with_mock_transport(monkeypatch, settings):
    """经真实 LangChain/SDK 序列化消息，再由 httpx 内存响应验证协议及 AIMessage 解析。"""
    import json

    def respond(request):
        """校验 Mock HTTP 请求并返回标准 Chat Completions JSON，不进行网络通信。"""
        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == f"Bearer {settings.api_key.get_secret_value()}"
        body = json.loads(request.content)
        assert body["model"] == settings.model
        assert body.get("max_completion_tokens", body.get("max_tokens")) == 16_000
        assert [message["role"] for message in body["messages"]] == ["system", "user"]
        assert body["messages"][1]["content"] == "模拟输入"
        assert request.extensions["timeout"]["read"] == settings.timeout
        return httpx.Response(200, json={
            "id": "mock-id", "object": "chat.completion", "created": 0, "model": settings.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "模拟回答"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
            timeout=settings.timeout, max_retries=0, use_responses_api=False,
            temperature=None, http_client=http_client,
        )
        monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
        response = LLMClient(settings).invoke([
            SystemMessage(content="模拟系统提示"), HumanMessage(content="模拟输入"),
        ])
    assert isinstance(response, AIMessage)
    assert response.content == "模拟回答"
    # ChatOpenAI 可能使用 LangChain run ID；不把供应商原始 ID 当成固定映射。
    assert response.id
    assert response.usage_metadata["total_tokens"] == 8
    assert response.response_metadata["finish_reason"] == "stop"


@pytest.mark.parametrize(("failure", "expected"), [(401, "authentication"), (429, "rate_limit"), (500, "api_status"), ("timeout", "timeout")])
def test_sdk_errors_with_mock_transport(monkeypatch, settings, caplog, failure, expected):
    """经真实 SDK 模拟 HTTP 错误或超时，验证不重试且不泄露供应商错误正文。"""
    secret = settings.api_key.get_secret_value()
    requests = []

    def respond(request):
        """记录内存请求并注入错误或超时；返回 Mock 响应，不连接网络。"""
        requests.append(request)
        if failure == "timeout":
            raise httpx.ReadTimeout(secret, request=request)
        return httpx.Response(failure, json={"error": {"message": secret}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
            timeout=settings.timeout, max_retries=0, use_responses_api=False,
            temperature=None, http_client=http_client,
        )
        monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
        with pytest.raises(LLMError) as caught:
            LLMClient(settings).invoke([HumanMessage(content="模拟输入")])
    assert caught.value.code == expected
    assert len(requests) == 1
    assert secret not in caplog.text
    assert secret not in "".join(traceback.format_exception(caught.value))
