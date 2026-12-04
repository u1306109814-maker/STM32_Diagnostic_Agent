"""用模拟模型验证 Agent 循环、消息关联、退出状态和 CLI。"""

import json
import logging
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI

from stm32_diagnostic_agent.agent import AgentLoop
from stm32_diagnostic_agent.agent import run as cli
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.llm import client as client_module
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool


def request(name, call_id, **args):
    """生成含一个调用 ID 和参数的模拟 LangChain 请求。"""
    return {"name": name, "id": call_id, "args": args}


def test_direct_answer_and_independent_runs():
    """直接回答不触发工具，同一 runner 的两次任务互不共享历史。"""
    llm = Mock()
    answer = AIMessage(content="直接回答", response_metadata={"finish_reason": "stop"})
    llm.invoke.return_value = answer
    registry = create_tool_registry()
    runner = AgentLoop(llm, registry, system_message="自定义系统消息")
    first = runner.run("任务一")
    second = runner.run("任务二")
    assert first.status == "completed" and first.answer == "直接回答"
    assert first.model_rounds == 1 and first.tool_calls == 0
    assert isinstance(first.messages[0], SystemMessage) and first.messages[0].content == "自定义系统消息"
    assert isinstance(first.messages[1], HumanMessage) and second.messages[1].content == "任务二"
    assert first.messages[-1] is answer
    assert llm.invoke.call_args.kwargs["tools"] == registry.list_tools()


def test_single_tool_call_preserves_ai_and_tool_message():
    """真实模拟设备工具返回 JSON，第二轮收到完整的原对象及原始调用 ID。"""
    llm = Mock()
    first = AIMessage(content="", tool_calls=[request("read_temperature", "c1", device_id="SIM-002")],
                      response_metadata={"test_metadata": 1})
    llm.invoke.side_effect = [first, AIMessage(content="模拟温度 87.6°C")]
    result = AgentLoop(llm, create_tool_registry()).run("查温度")
    assert result.status == "completed" and result.tool_calls == 1
    second_input = llm.invoke.call_args_list[1].args[0]
    assert second_input[2] is first
    reply = second_input[3]
    assert isinstance(reply, ToolMessage) and reply.tool_call_id == "c1" and reply.name == "read_temperature"
    assert json.loads(reply.content)["temperature_c"] == 87.6


def test_multiple_rounds_and_knowledge_evidence():
    """先查编号，再串行处理多工具，并把知识原文及来源完整交给模型。"""
    registry = create_tool_registry()
    registry.remove("search_knowledge")
    hit = RetrievalResult("doc-1", "模拟串口说明", 0.1, {"source": "sim.md", "page": 2})
    row = RankedChunk(hit, 1)
    retrieve = Mock(return_value=ControlledResults([row], [row], [row], 6, "disabled"))
    registry.register(create_knowledge_tool(retrieve))
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[request("get_device_id", "id", device_name="控制板 B")]),
        AIMessage(content="", tool_calls=[
            request("read_voltage", "volt", device_id="SIM-002"),
            request("search_knowledge", "kb", query="串口无输出"),
        ]),
        AIMessage(content="模拟设备读数及参考来源"),
    ]
    result = AgentLoop(llm, registry).run("检查模拟设备并查资料")
    assert result.status == "completed" and result.model_rounds == 3 and result.tool_calls == 3
    assert [item.call_id for item in result.trace] == ["id", "volt", "kb"]
    third_input = llm.invoke.call_args_list[2].args[0]
    assert [item.tool_call_id for item in third_input if isinstance(item, ToolMessage)] == ["id", "volt", "kb"]
    saved = json.loads(third_input[-1].content)["results"][0]["hit"]
    assert saved["text"] == "模拟串口说明" and saved["metadata"] == {"source": "sim.md", "page": 2}
    retrieve.assert_called_once_with("串口无输出", "hybrid", {})


def test_failed_calls_remain_correlated_and_logs_redact(caplog):
    """未知工具、非法参数和执行异常分别回传错误，并保护参数和异常正文。"""
    registry = create_tool_registry()

    def broken(query: str) -> str:
        """抛出模拟工具异常以验证脱敏。"""
        raise RuntimeError("secret-test-error")

    registry.register(StructuredTool.from_function(broken))
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[
            request("unknown", "c1"), request("read_voltage", "c2", device_id=1),
            request("broken", "c3", query="secret-test-input"),
            request("read_fault_code", "c4", device_id="SIM-002"),
        ]),
        AIMessage(content="部分数据可用"),
    ]
    with caplog.at_level(logging.INFO):
        result = AgentLoop(llm, registry).run("测试")
    assert result.status == "failed" and result.error_code == "unresolved_tools" and result.tool_calls == 4
    assert [item.error_code for item in result.trace] == [
        "unknown_tool", "invalid_arguments", "tool_failed", None,
    ]
    replies = llm.invoke.call_args.args[0][-4:]
    assert [message.tool_call_id for message in replies] == ["c1", "c2", "c3", "c4"]
    assert [message.status for message in replies] == ["error", "error", "error", "success"]
    assert json.loads(replies[2].content)["code"] == "tool_failed"
    assert "secret-test" not in caplog.text
    assert "SIM-002" in caplog.text and "c3" in caplog.text


def test_parsed_failure_with_valid_id_gets_error_tool_message():
    """解析失败但可关联的调用保留原 AIMessage，并回传同 ID 的错误。"""
    response = AIMessage(content="", invalid_tool_calls=[
        {"name": "read_voltage", "id": "bad-args", "args": "{", "error": "parse"},
    ])
    llm = Mock()
    llm.invoke.side_effect = [response, AIMessage(content="参数错误")]
    result = AgentLoop(llm, create_tool_registry()).run("检查")
    assert result.status == "failed" and result.error_code == "unresolved_tools"
    assert result.messages[2] is response
    assert result.messages[3].tool_call_id == "bad-args"
    assert result.messages[3].status == "error"
    assert result.trace[0].error_code == "invalid_arguments"


def test_http_protocol_closes_mixed_request_batch(settings, monkeypatch):
    """模拟两次 HTTP 响应，确认有效及非法参数请求在传输层都关联原 ID。"""
    rounds = []

    def respond(request):
        """第一轮返回一条有效请求和一条坏 JSON，第二轮检查实际请求体。"""
        payload = json.loads(request.content)
        rounds.append(payload)
        if len(rounds) == 1:
            message = {"role": "assistant", "content": None, "tool_calls": [
                {"id": "ok-id", "type": "function",
                 "function": {"name": "read_voltage", "arguments": '{"device_id":"SIM-001"}'}},
                {"id": "bad-id", "type": "function",
                 "function": {"name": "read_temperature", "arguments": "{"}},
            ]}
            finish = "tool_calls"
        else:
            assert [row["role"] for row in payload["messages"]] == ["system", "user", "assistant", "tool", "tool"]
            assert [row["id"] for row in payload["messages"][2]["tool_calls"]] == ["ok-id", "bad-id"]
            assert [row["tool_call_id"] for row in payload["messages"][-2:]] == ["ok-id", "bad-id"]
            assert json.loads(payload["messages"][-1]["content"])["code"] == "invalid_arguments"
            message, finish = {"role": "assistant", "content": "电压可用，温度参数有误。"}, "stop"
        return httpx.Response(200, json={
            "id": f"test-{len(rounds)}", "created": 0, "object": "chat.completion", "model": settings.model,
            "choices": [{"index": 0, "finish_reason": finish, "message": message}],
        })

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        model = ChatOpenAI(
            api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
            max_retries=0, use_responses_api=False, http_client=http_client,
        )
        monkeypatch.setattr(client_module, "create_chat_model", lambda _: model)
        result = AgentLoop(LLMClient(settings), create_tool_registry()).run("查电压与温度")
    assert result.status == "failed" and result.error_code == "unresolved_tools" and len(rounds) == 2


@pytest.mark.parametrize("kind", ["missing_id", "duplicate_id", "invalid_missing_id", "invalid_missing_name"])
def test_unmatchable_response_stops_entire_batch(kind):
    """无法合法关联时不执行整批请求，保留原模型响应供排查。"""
    calls = [request("read_voltage", "c1", device_id="SIM-001")]
    invalid = []
    if kind in ("missing_id", "duplicate_id"):
        calls.append(request("read_voltage", None if kind == "missing_id" else "c1", device_id="SIM-002"))
    else:
        invalid.append({"name": None if kind == "invalid_missing_name" else "read_voltage",
                        "id": None if kind == "invalid_missing_id" else "c2", "args": "{"})
    response = AIMessage(content="", tool_calls=calls, invalid_tool_calls=invalid)
    llm = Mock()
    llm.invoke.return_value = response
    result = AgentLoop(llm, create_tool_registry("missing.json")).run("检查")
    assert result.status == "failed" and result.error_code == "invalid_tool_association"
    assert result.rejected_response is response and result.tool_calls == 0
    assert len(result.messages) == 2
    llm.invoke.assert_called_once()


@pytest.mark.parametrize(("limits", "code"), [
    ({"max_rounds": 1}, "max_rounds"), ({"max_tool_calls": 1}, "max_tool_calls"),
    ({"max_tool_calls": 0}, "max_tool_calls"),
])
def test_limits_close_skipped_batch_without_execution(limits, code):
    """最后一轮或超额时关闭待办关联，返回上限状态。"""
    llm = Mock()
    llm.invoke.return_value = AIMessage(content="未完成文本", tool_calls=[
        request("read_voltage", "one", device_id="SIM-001"),
        request("read_temperature", "two", device_id="SIM-002"),
    ])
    result = AgentLoop(llm, create_tool_registry("missing.json"), **limits).run("检查")
    assert result.status == "limit_reached" and result.error_code == code and result.answer is None
    assert result.tool_calls == 0 and result.model_rounds == 1
    assert [item.status for item in result.trace] == ["skipped", "skipped"]
    assert [item.tool_call_id for item in result.messages[-2:]] == ["one", "two"]
    llm.invoke.assert_called_once()


def test_exact_budget_can_still_generate_final_answer():
    """工具次数恰好用完时仍允许剩余的一轮生成最终答复。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[request("read_voltage", "one", device_id="SIM-001")]),
        AIMessage(content="完成"),
    ]
    result = AgentLoop(llm, create_tool_registry(), max_rounds=2, max_tool_calls=1).run("检查")
    assert result.status == "completed" and result.tool_calls == 1


@pytest.mark.parametrize(("response", "error"), [
    (LLMError("秘钥不可见", code="timeout"), "timeout"),
    (AIMessage(content=""), "empty_answer"),
    (AIMessage(content="不完整", response_metadata={"finish_reason": "length"}), "incomplete_answer"),
])
def test_model_failures(response, error):
    """模型失败、空回答和截断回答均不能成为成功结果。"""
    llm = Mock()
    llm.invoke.side_effect = [response]
    result = AgentLoop(llm, create_tool_registry()).run("检查")
    assert result.status == "failed" and result.error_code == error and result.answer is None
    assert "秘钥" not in result.error_message


@pytest.mark.parametrize("reason", ["length", "content_filter"])
def test_incomplete_tool_batch_is_closed_without_execution(reason):
    """已解析的调用也不能来自未正常结束的模型响应。"""
    llm = Mock()
    response = AIMessage(content="", tool_calls=[request("read_voltage", "v", device_id="SIM-002")],
                         response_metadata={"finish_reason": reason})
    llm.invoke.return_value = response
    result = AgentLoop(llm, create_tool_registry()).run("检查")
    assert result.status == "failed" and result.error_code == "incomplete_answer" and result.tool_calls == 0
    assert result.messages[-2] is response
    assert result.messages[-1].tool_call_id == "v" and result.messages[-1].status == "error"
    assert result.trace[0].status == "skipped"
    llm.invoke.assert_called_once()


def test_success_in_same_batch_does_not_clear_invalid_arguments():
    """同一批次里一台设备的成功读数不会把另一条非法请求标为已纠正。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[
            request("read_voltage", "invalid", device_id=1),
            request("read_voltage", "valid", device_id="SIM-002"),
        ]),
        AIMessage(content="已读取部分设备电压。"),
    ]
    result = AgentLoop(llm, create_tool_registry()).run("检查")
    assert result.status == "failed" and result.error_code == "unresolved_tools"
    assert result.answer == "已读取部分设备电压。"
    assert [item.status for item in result.trace] == ["error", "ok"]


def test_cli_summary_and_input_validation(monkeypatch, capsys):
    """CLI 输出模型答复、参数摘要和模拟读数，校验上限及空任务。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[request("read_voltage", "v", device_id="SIM-002")]),
        AIMessage(content="模拟结果"),
    ]
    monkeypatch.setattr(cli, "LLMClient", lambda _: llm)
    monkeypatch.setattr(cli, "load_settings", Mock())
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    assert cli.main(["读电压", "--verbose"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["trace"][0]["arguments"] == {"device_id": "SIM-002"}
    assert output["tool_results"][0]["voltage_v"] == 2.8
    assert output["tool_results"][0]["simulated"] is True
    assert cli.main(["读电压", "--max-rounds", "0"]) == 1
    assert cli.main([" "]) == 1
