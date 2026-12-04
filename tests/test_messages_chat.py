"""离线验证固定两轮入口与 LLMClient 集成；不读取本地密钥或访问真实 API。"""

import json
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.llm import client as client_module
from stm32_diagnostic_agent.messages import MessageManager, chat


def test_two_rounds_keep_complete_history(monkeypatch, settings, capsys):
    """验证第 2 次请求包含第 1 轮完整 AIMessage，最终产生 5 条有序消息。"""
    history = MessageManager("测试系统")
    responses = [AIMessage(content="已记住", response_metadata={"test": "first"}), AIMessage(content="DEMO-STM32-01")]
    client = Mock()
    client.invoke.side_effect = responses
    monkeypatch.setattr(chat, "MessageManager", Mock(return_value=history))
    monkeypatch.setattr(chat, "load_settings", Mock(return_value=settings))
    monkeypatch.setattr(chat, "LLMClient", Mock(return_value=client))
    assert chat.main() == 0
    requests = [call.args[0] for call in client.invoke.call_args_list]
    assert [len(messages) for messages in requests] == [2, 4]
    assert requests[1][2] is responses[0]
    assert [type(message) for message in history.get_messages()] == [SystemMessage, HumanMessage, AIMessage, HumanMessage, AIMessage]
    assert history.get_messages()[-1] is responses[1]
    assert "5 条消息" in capsys.readouterr().out


def test_two_rounds_with_real_llm_client_and_mock_http(monkeypatch, settings, capsys):
    """经真实 LLMClient/ChatOpenAI/SDK 在内存中模拟两轮协议，验证历史被发送。"""
    requests = []

    def respond(request):
        """保存内存请求并按轮次给出模拟回答，不访问外部网络。"""
        payload = json.loads(request.content)
        requests.append(payload)
        answer = "已记住" if len(requests) == 1 else "DEMO-STM32-01"
        return httpx.Response(200, json={
            "id": f"mock-{len(requests)}", "object": "chat.completion", "created": 0,
            "model": settings.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": answer}, "finish_reason": "stop"}],
        })

    monkeypatch.setattr(chat, "load_settings", Mock(return_value=settings))
    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
            timeout=settings.timeout, max_retries=0, temperature=None, use_responses_api=False,
            http_client=http_client,
        )
        monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
        assert chat.main() == 0
    assert len(requests) == 2
    assert [message["role"] for message in requests[0]["messages"]] == ["system", "user"]
    assert [message["role"] for message in requests[1]["messages"]] == ["system", "user", "assistant", "user"]
    assert requests[1]["messages"][2]["content"] == "已记住"
    assert "DEMO-STM32-01" in capsys.readouterr().out


def test_configuration_error_before_request(monkeypatch, capsys):
    """验证配置失败时返回 1，不创建客户端或发请求。"""
    monkeypatch.setattr(chat, "load_settings", Mock(side_effect=ConfigurationError("配置缺失")))
    constructor = Mock()
    monkeypatch.setattr(chat, "LLMClient", constructor)
    assert chat.main() == 1
    constructor.assert_not_called()
    assert "配置缺失" in capsys.readouterr().out


@pytest.mark.parametrize("failed_round", [1, 2])
def test_request_failure_preserves_actual_history(monkeypatch, settings, capsys, failed_round):
    """验证请求失败只保留实际发生的消息，不伪造回答或继续下一次请求。"""
    history = MessageManager("测试系统")
    client = Mock()
    failure = LLMError("模拟超时", code="timeout")
    client.invoke.side_effect = [failure] if failed_round == 1 else [AIMessage(content="第一轮回答"), failure]
    monkeypatch.setattr(chat, "MessageManager", Mock(return_value=history))
    monkeypatch.setattr(chat, "load_settings", Mock(return_value=settings))
    monkeypatch.setattr(chat, "LLMClient", Mock(return_value=client))
    assert chat.main() == 1
    assert client.invoke.call_count == failed_round
    assert len(history.get_messages()) == failed_round * 2
    assert isinstance(history.get_messages()[-1], HumanMessage)
    assert "模拟超时" in capsys.readouterr().out


@pytest.mark.parametrize("invalid", [False, True])
def test_unexpected_tool_request_stops_without_execution(monkeypatch, settings, capsys, invalid):
    """验证普通对话遇到有效或解析失败的工具请求均停止，不伪造工具结果。"""
    history = MessageManager("测试系统")
    response = AIMessage(content="", tool_calls=[{"name": "not_executed", "args": {}, "id": "call_1", "type": "tool_call"}])
    if invalid:
        response = AIMessage(content="", invalid_tool_calls=[{
            "name": "not_executed", "args": "{bad-json", "id": "call_1", "error": "mock parse error", "type": "invalid_tool_call",
        }])
    client = Mock()
    client.invoke.return_value = response
    monkeypatch.setattr(chat, "MessageManager", Mock(return_value=history))
    monkeypatch.setattr(chat, "load_settings", Mock(return_value=settings))
    monkeypatch.setattr(chat, "LLMClient", Mock(return_value=client))
    assert chat.main() == 1
    assert history.get_messages()[-1] is response
    assert len(history.get_messages()) == 3
    client.invoke.assert_called_once()
    assert "不执行工具" in capsys.readouterr().out
