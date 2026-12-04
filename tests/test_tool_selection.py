"""验证现有 LLM 的可选工具绑定和独立 CLI，所有响应均离线模拟。"""

import json
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langchain_openai import ChatOpenAI

from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.llm import client as client_module
from stm32_diagnostic_agent.tools import check
from stm32_diagnostic_agent.tools.catalog import create_tool_registry


def test_wire_protocol_keeps_full_tool_request(settings, monkeypatch):
    """使用实际 LangChain 绑定和内存 HTTP 验证工具 Schema 与完整 AIMessage。"""
    tools = create_tool_registry().list_tools()

    def respond(request):
        """校验发给供应商的工具定义，返回一次模拟选择。"""
        body = json.loads(request.content)
        assert [row["function"]["name"] for row in body["tools"]] == [tool.name for tool in tools]
        assert body["tools"][1]["function"]["parameters"]["required"] == ["device_id"]
        return httpx.Response(200, json={
            "id": "test", "object": "chat.completion", "created": 0, "model": settings.model,
            "choices": [{"index": 0, "finish_reason": "tool_calls", "message": {
                "role": "assistant", "content": None, "tool_calls": [
                    {"id": "call_42", "type": "function",
                     "function": {"name": "read_temperature", "arguments": '{"device_id":"SIM-002"}'}},
                ],
            }}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
            max_retries=0, use_responses_api=False, http_client=http_client,
        )
        monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
        response = LLMClient(settings).invoke([HumanMessage(content="读温度")], tools=tools)
    assert isinstance(response, AIMessage)
    assert response.tool_calls == [
        {"name": "read_temperature", "args": {"device_id": "SIM-002"}, "id": "call_42", "type": "tool_call"},
    ]


def test_binding_failure_uses_safe_llm_error(settings, monkeypatch):
    """绑定异常走原有 LLM 异常边界且不回显底层内容。"""
    model = Mock()
    model.bind_tools.side_effect = RuntimeError("sensitive test value")
    monkeypatch.setattr(client_module, "create_chat_model", Mock(return_value=model))
    with pytest.raises(LLMError) as caught:
        LLMClient(settings).invoke([HumanMessage(content="Q")], tools=create_tool_registry().list_tools())
    assert caught.value.code == "unexpected" and "sensitive" not in str(caught.value)
    model.invoke.assert_not_called()


def test_cli_lists_schema_and_calls(capsys, monkeypatch):
    """CLI 可以离线查看定义及直接查询模拟数据，非法输入返回明确错误。"""
    from io import StringIO

    assert check.main(["list"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 5
    assert check.main(["schema", "get_device_id"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["function"]["name"] == "get_device_id"
    monkeypatch.setattr(check.sys, "stdin", StringIO('{"device_id":"SIM-002"}'))
    assert check.main(["call", "read_temperature", "--args", "-"]) == 0
    assert json.loads(capsys.readouterr().out)["temperature_c"] == 87.6
    assert check.main(["call", "read_voltage", "--args", "{}"]) == 1
    assert json.loads(capsys.readouterr().out)["status"] == "error"
    assert check.main(["call", "unknown", "--args", "{}"]) == 1


@pytest.mark.parametrize(("calls", "status", "issue"), [
    ([{"name": "read_voltage", "args": {"device_id": "SIM-001"}, "id": "call_1"}], "selected", None),
    ([], "no_tool_calls", None),
    ([{"name": "unknown", "args": {}, "id": "call_1"}], "invalid_tool_calls", "unknown_tool"),
    ([{"name": "read_voltage", "args": {"device_id": 1}, "id": "call_1"}], "invalid_tool_calls", "invalid_arguments"),
    ([{"name": "read_voltage", "args": {"device_id": "SIM-001"}, "id": None}], "invalid_tool_calls", "invalid_call_id"),
])
def test_cli_selection_never_executes_tools(calls, status, issue, monkeypatch, capsys):
    """检查模型调用请求和错误分类，同时确认没有实际运行工具。"""
    registry = create_tool_registry("missing-device-data.json")
    factory = Mock()
    factory.return_value.invoke.return_value = AIMessage(content="", tool_calls=calls)
    monkeypatch.setattr(check, "create_tool_registry", lambda: registry)
    monkeypatch.setattr(check, "load_settings", Mock())
    monkeypatch.setattr(check, "LLMClient", factory)
    assert check.main(["select", "读模拟设备电压"]) == int(status != "selected")
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == status
    if issue:
        assert issue in result["issues"]
    assert factory.return_value.invoke.call_args.kwargs["tools"] == registry.list_tools()
