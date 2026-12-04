"""对真实连通性入口进行离线测试；替换配置及客户端，不执行真实 API 请求。"""

from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.llm import check


def test_check_success(monkeypatch, settings, capsys):
    """验证连通性入口发出两条消息并返回 0，不打印响应内容或配置。"""
    client = Mock()
    client.invoke.return_value = AIMessage(content=settings.api_key.get_secret_value())
    monkeypatch.setattr(check, "load_settings", Mock(return_value=settings))
    monkeypatch.setattr(check, "LLMClient", Mock(return_value=client))
    assert check.main() == 0
    messages = client.invoke.call_args.args[0]
    assert isinstance(messages[0], SystemMessage)
    assert isinstance(messages[1], HumanMessage)
    output = capsys.readouterr().out
    assert "成功" in output
    assert settings.api_key.get_secret_value() not in output


def test_check_configuration_failure(monkeypatch, capsys):
    """验证配置失败返回 1，并在请求前结束。"""
    monkeypatch.setattr(check, "load_settings", Mock(side_effect=ConfigurationError("配置缺失")))
    constructor = Mock()
    monkeypatch.setattr(check, "LLMClient", constructor)
    assert check.main() == 1
    constructor.assert_not_called()
    assert "配置缺失" in capsys.readouterr().out


def test_check_request_failure(monkeypatch, settings, capsys):
    """验证请求失败以安全错误提示结束，返回 1。"""
    client = Mock()
    client.invoke.side_effect = LLMError("请求超时", code="timeout")
    monkeypatch.setattr(check, "load_settings", Mock(return_value=settings))
    monkeypatch.setattr(check, "LLMClient", Mock(return_value=client))
    assert check.main() == 1
    assert "请求超时" in capsys.readouterr().out
