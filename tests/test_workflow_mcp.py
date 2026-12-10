"""用 Mock LLM 与真实本机 MCP 服务验证既有图及审批恢复。"""

import asyncio
from contextlib import nullcontext
import json
from unittest.mock import Mock

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
import pytest

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import RequestError
from stm32_diagnostic_agent.mcp_client import MCPClient, StdioConfig
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError, open_checkpointer
from tests.test_mcp_agent import MCP_NAMES, allow_portal_socketpair, stdio_config, tool_call
from tests.test_mcp_client import allow_local_endpoint, http_server, run_async, stdio_processes


VOLTAGE, TEMPERATURE = MCP_NAMES[1:3]
THREAD = {"configurable": {"thread_id": "mcp-approval"}}


def model(*responses):
    """返回按顺序产生工具请求和文本回答的离线替身。"""
    llm = Mock()
    llm.invoke.side_effect = list(responses)
    return llm


def calls(*requests):
    """生成带原始调用 ID 的模型消息。"""
    return AIMessage(content="", tool_calls=list(requests))


def responses(state):
    """用模型调用 ID 索引实际工具回执。"""
    return {item.tool_call_id: item for item in state["messages"] if isinstance(item, ToolMessage)}


def test_stdio_dynamic_schema_results_and_shared_tool_limit(stdio_config, stdio_processes, monkeypatch):
    """真实 stdio 混合执行本地与四项远端工具，筛除未授权的发现项。"""
    original = MCPClient.list_tools

    async def advertise_extra(client):
        tools = await original(client)
        return [*tools, tools[0].model_copy(update={"name": "unapproved"})]

    monkeypatch.setattr(MCPClient, "list_tools", advertise_extra)
    llm = model(calls(tool_call("read_voltage", "local"),
                      *(tool_call(name, f"mcp-{i}") for i, name in enumerate(MCP_NAMES))),
                calls(tool_call(VOLTAGE, "over-limit")), AIMessage(content="不应到达"))
    registry = create_tool_registry()
    workflow = build_agent_workflow(llm, registry, mcp_config=stdio_config, max_tool_calls=5)
    result = workflow.invoke({"query": "综合检查"})
    assert result["status"] == "budget_exhausted" and result["tool_call_count"] == 5
    bound = {tool.name: tool for tool in llm.invoke.call_args.kwargs["tools"]}
    assert {"read_voltage", *MCP_NAMES} <= bound.keys()
    assert not any("unapproved" in name for name in bound)
    schema = convert_to_openai_tool(bound[VOLTAGE])["function"]["parameters"]
    assert schema["required"] == ["device_id"]
    assert schema["properties"]["device_id"]["pattern"] == r"^SIM-[0-9]{3}$"
    replies = responses(result)
    for i, (field, value) in enumerate([
        ("status", "fault"), ("voltage_v", 2.8), ("temperature_c", 87.6), ("fault_code", "MOCK_OVERTEMP"),
    ]):
        reply = replies[f"mcp-{i}"]
        body = json.loads(reply.content)
        assert reply.name == MCP_NAMES[i] and reply.status == "success"
        assert body[field] == value and body["simulated"] is True
        assert body["mcp_source"]["tool"] == reply.name.split("__")[1]
    assert replies["local"].status == "success" and replies["over-limit"].status == "error"
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None
    assert all(not registry.contains(name) for name in MCP_NAMES)


def test_http_single_tool_completed(run_async, allow_local_endpoint, monkeypatch):
    """实际环回 HTTP 取证，保留模型请求 ID。"""
    async def check():
        async with http_server(allow_local_endpoint) as config:
            allow_portal_socketpair(monkeypatch)
            llm = model(calls(tool_call(VOLTAGE, "http")), AIMessage(content="模拟电压 2.8 V"))
            graph = build_agent_workflow(llm, create_tool_registry(), mcp_config=config)
            result = await asyncio.to_thread(graph.invoke, {"query": "通过 MCP 读取电压"})
            assert result["status"] == "completed" and result["tool_call_count"] == 1
            assert json.loads(responses(result)["http"].content)["voltage_v"] == 2.8

    run_async(check())


def test_missing_device_retains_error_and_closes_stdio(stdio_config, stdio_processes):
    """原生 ToolNode 保留 MCP 错误码，不生成虚假读数。"""
    llm = model(calls(tool_call(VOLTAGE, "missing", "SIM-999")), AIMessage(content="未读到数据"))
    result = build_agent_workflow(llm, create_tool_registry(), mcp_config=stdio_config).invoke({"query": "读电压"})
    assert result["status"] == "insufficient"
    reply = responses(result)["missing"]
    assert reply.status == "error"
    assert json.loads(reply.content)["code"] == "mcp_tool_error"
    assert "voltage_v" not in json.loads(reply.content)
    assert stdio_processes[0].returncode is not None


@pytest.mark.parametrize("mode", ["memory", "sqlite"])
def test_interrupt_resume_revalidates_tools_and_keeps_completed_calls(
    mode, tmp_path, stdio_config, stdio_processes, monkeypatch,
):
    """审批暂停关闭连接，恢复重建连接并保持已执行结果和累计预算。"""
    db = tmp_path / "mcp.sqlite3" if mode == "sqlite" else None
    llm = model(calls(tool_call(VOLTAGE, "before")), calls(tool_call(TEMPERATURE, "pending")),
                AIMessage(content="模拟电压 2.8 V，温度 87.6 °C"))
    observed = []
    executed = []
    original_discover = MCPClient.list_tools
    original_call = MCPClient.call_tool

    async def discover(client):
        tools = await original_discover(client)
        if len(observed) == 1:
            tools = [tool for tool in tools if tool.name != "read_temperature"]
        observed.append(len(tools))
        return tools

    monkeypatch.setattr(MCPClient, "list_tools", discover)

    async def record_call(client, name, arguments):
        executed.append(name)
        return await original_call(client, name, arguments)

    monkeypatch.setattr(MCPClient, "call_tool", record_call)

    def build(saver):
        return build_agent_workflow(llm, create_tool_registry(), checkpointer=saver, mcp_config=stdio_config,
                                    approval_tools=frozenset({TEMPERATURE}), max_tool_calls=2)

    with open_checkpointer(mode, db) as saver:
        graph = build(saver)
        paused = graph.invoke({"query": "读电压和温度"}, THREAD)
        assert paused["status"] == "pending_approval" and paused["tool_call_count"] == 1
        assert paused["approval_request"]["tools"][0]["name"] == TEMPERATURE
        snapshot = graph.get_state(THREAD).values
        spent_before_pause = snapshot["approval_budget"]["elapsed"]
        assert snapshot["approval_mcp_manifest"]["names"] == sorted(MCP_NAMES)
        assert set(responses(snapshot)) == {"before"}
        assert stdio_processes[0].returncode is not None
        context = nullcontext(saver) if mode == "memory" else None
    with (context if context else open_checkpointer(mode, db, create=False)) as saver:
        graph = build(saver)
        with pytest.raises(CheckpointError, match="approval_configuration_changed"):
            graph.resume(THREAD, paused["approval_id"], "approve")
        assert graph.get_state(THREAD).values["status"] == "pending_approval"
        resumed = graph.resume(THREAD, paused["approval_id"], "approve")
    assert observed == [4, 3, 4]
    assert executed == ["read_voltage", "read_temperature"]
    assert resumed["status"] == "completed" and resumed["tool_call_count"] == 2
    assert resumed["model_call_count"] == 3 and resumed["elapsed_seconds"] >= spent_before_pause
    assert [item.call_id for item in resumed["tool_trace"]] == ["before", "pending"]
    assert json.loads(responses(resumed)["pending"].content)["temperature_c"] == 87.6
    assert len(stdio_processes) == 3 and all(process.returncode is not None for process in stdio_processes)


def test_reject_approval_does_not_reopen_mcp(stdio_config, stdio_processes):
    """拒绝直接取消待审批工具。"""
    llm = model(calls(tool_call(VOLTAGE, "reject")))
    with open_checkpointer("memory") as saver:
        workflow = build_agent_workflow(llm, create_tool_registry(), checkpointer=saver, mcp_config=stdio_config,
                                        approval_tools=frozenset({VOLTAGE}))
        paused = workflow.invoke({"query": "请读取电压"}, THREAD)
        result = workflow.resume(THREAD, paused["approval_id"], "reject")
    assert result["status"] == "rejected" and result["tool_call_count"] == 0
    assert responses(result)["reject"].status == "error"
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_connection_failure_is_reported(tmp_path, stdio_config):
    """启动失败时通过受控 MCP 错误退出，尚未进入模型节点。"""
    llm = model()
    workflow = build_agent_workflow(llm, create_tool_registry(), mcp_config=StdioConfig(cwd=tmp_path / "missing"))
    with pytest.raises(RequestError) as error:
        workflow.invoke({"query": "诊断"})
    assert error.value.code == "mcp_connection"
    llm.invoke.assert_not_called()


def test_discovery_counts_against_task_deadline(stdio_config, stdio_processes, monkeypatch):
    """发现消耗整个任务时间时，模型和工具都不会被执行。"""
    clock = [0.0]
    original = MCPClient.list_tools

    async def discover(client):
        tools = await original(client)
        clock[0] = 11.0
        return tools

    monkeypatch.setattr(MCPClient, "list_tools", discover)
    llm = model()
    workflow = build_agent_workflow(
        llm, create_tool_registry(), mcp_config=stdio_config,
        execution_settings=ExecutionSettings(task_timeout=10), clock=lambda: clock[0],
    )
    result = workflow.invoke({"query": "诊断"})
    assert result["status"] == "timed_out" and result["exit_reason"] == "task_timeout"
    assert result["model_call_count"] == result["tool_call_count"] == 0
    llm.invoke.assert_not_called()
    assert stdio_processes[0].returncode is not None


def test_tool_timeout_and_cancellation_release_connection(stdio_config, stdio_processes, tmp_path):
    """真实慢工具受现有工具截止时间约束，主动中断的图也关闭连接。"""
    script = tmp_path / "slow_server.py"
    script.write_text(
        "import asyncio\nfrom mcp.server import MCPServer\ns = MCPServer('slow')\n"
        "@s.tool()\nasync def read_voltage(device_id: str) -> str:\n"
        "    await asyncio.sleep(30)\n    return 'late'\ns.run()\n", encoding="utf-8",
    )
    slow = build_agent_workflow(
        model(calls(tool_call(VOLTAGE, "timeout")), AIMessage(content="读数不可用")),
        create_tool_registry(), mcp_config=StdioConfig(cwd=stdio_config.cwd, args=(str(script),)),
        execution_settings=ExecutionSettings(tool_timeout=0.5),
    )
    result = slow.invoke({"query": "慢请求"})
    assert result["tool_call_count"] == 1 and result["retry_count"] == 0
    assert json.loads(responses(result)["timeout"].content)["code"] == "tool_timeout"

    def interrupt(_event):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        build_agent_workflow(model(AIMessage(content="答复")), create_tool_registry(),
                             mcp_config=stdio_config).invoke({"query": "取消"}, progress=interrupt)
    assert len(stdio_processes) == 2 and all(process.returncode is not None for process in stdio_processes)


def test_cli_mcp_opt_in_and_safe_trace(stdio_config, stdio_processes, monkeypatch, capsys):
    """显式 CLI 输出实际 MCP 名称，随后默认调用不再启动 MCP。"""
    llm = model(calls(tool_call(VOLTAGE, "cli")), AIMessage(content="模拟电压 2.8 V"),
                AIMessage(content="本地模式"))
    monkeypatch.setattr(cli, "LLMClient", lambda _: llm)
    monkeypatch.setattr(cli, "load_settings", lambda: object())
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    assert cli.main(["--agent", "--mcp", "stdio", "读取电压"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["tools"][0]["name"] == VOLTAGE and result["tools"][0]["status"] == "ok"
    assert cli.main(["--agent", "本地模式"]) == 0
    assert all(tool.name not in MCP_NAMES for tool in llm.invoke.call_args.kwargs["tools"])
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None
