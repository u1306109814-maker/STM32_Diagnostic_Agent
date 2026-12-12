"""用 Mock LLM 与真实本机 MCP Server 验证原生 Agent 的集成路径。"""

import asyncio
import json
import socket
import sys
import threading
from unittest.mock import Mock

from langchain_core.messages import AIMessage, ToolMessage
import pytest

from stm32_diagnostic_agent.agent import run as cli
from stm32_diagnostic_agent.agent.loop import AgentLoop
from stm32_diagnostic_agent.agent.mcp import run_with_mcp
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.execution import current_execution
from stm32_diagnostic_agent.mcp_client import MCPClient, StdioConfig
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from tests.test_mcp_client import (
    ORIGINAL_CONNECT, PROJECT_ROOT, allow_local_endpoint, http_server, run_async, stdio_processes,
)


MCP_NAMES = [
    "mcp_device__get_device_status", "mcp_device__read_voltage",
    "mcp_device__read_temperature", "mcp_device__get_fault_code",
]


def allow_portal_socketpair(monkeypatch):
    """仅放行 Windows 事件循环创建自唤醒通道时的本机连接。"""
    fallback = getattr(socket.socketpair, "__code__", None)
    previous = socket.socket.connect

    def connect(sock, address):
        if sys._getframe(1).f_code is fallback and address[0] == "127.0.0.1":
            return ORIGINAL_CONNECT(sock, address)
        return previous(sock, address)

    monkeypatch.setattr(socket.socket, "connect", connect)


@pytest.fixture
def stdio_config(monkeypatch):
    """在保持外部网络封锁时准备真实 stdio 连接参数。"""
    allow_portal_socketpair(monkeypatch)
    return StdioConfig(cwd=PROJECT_ROOT)


def tool_call(name, call_id, device_id="SIM-002"):
    """构造带模型原始 ID 的工具请求。"""
    return {"name": name, "args": {"device_id": device_id}, "id": call_id}


def test_real_stdio_routes_local_and_all_mcp_tools_over_one_connection(stdio_config, stdio_processes):
    """一任务共用同一 Server 子进程，全部响应维持 ToolMessage 关联。"""
    registry = create_tool_registry()
    local_tools = registry.list_tools()
    llm = Mock()
    names = ["read_voltage", *MCP_NAMES]
    calls = [tool_call(name, f"call-{i}") for i, name in enumerate(names)]
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=calls[:2]),
        AIMessage(content="", tool_calls=calls[2:]),
        AIMessage(content="模拟结果：2.8 V，87.6 °C。"),
    ]
    result = run_with_mcp(AgentLoop(llm, registry), "综合检查", stdio_config)
    assert result.status == "completed" and result.tool_calls == 5
    assert result.model_rounds == 3
    assert [tool.name for tool in llm.invoke.call_args.kwargs["tools"]] == [
        *[tool.name for tool in local_tools], *MCP_NAMES,
    ]
    messages = [message for message in result.messages if isinstance(message, ToolMessage)]
    assert [message.tool_call_id for message in messages] == [call["id"] for call in calls]
    assert all(message.status == "success" for message in messages)
    data = [json.loads(message.content) for message in messages]
    assert all(entry["simulated"] is True for entry in data)
    assert data[0]["voltage_v"] == data[2]["voltage_v"] == 2.8
    assert data[1]["status"] == "fault"
    assert data[3]["temperature_c"] == 87.6
    assert data[4]["fault_code"] == "MOCK_OVERTEMP"
    assert [entry["mcp_source"]["tool"] for entry in data[1:]] == [name.split("__")[1] for name in MCP_NAMES]
    assert registry.list_tools() == local_tools
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_real_http_routes_mcp_tool_and_releases_connection(run_async, allow_local_endpoint, monkeypatch):
    """通过实际环回 HTTP 执行工具并恢复本地注册表。"""
    async def check():
        async with http_server(allow_local_endpoint) as config:
            allow_portal_socketpair(monkeypatch)
            llm = Mock()
            llm.invoke.side_effect = [
                AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "http-voltage")]),
                AIMessage(content="模拟电压 2.8 V"),
            ]
            registry = create_tool_registry()
            result = await asyncio.to_thread(run_with_mcp, AgentLoop(llm, registry), "读电压", config)
            assert result.status == "completed" and result.tool_calls == 1
            message = next(message for message in result.messages if isinstance(message, ToolMessage))
            assert message.tool_call_id == "http-voltage" and message.status == "success"
            assert json.loads(message.content)["voltage_v"] == 2.8
            assert not registry.contains(MCP_NAMES[1])

    run_async(check())


def test_missing_mcp_device_returns_failed_tool_message(stdio_config, stdio_processes):
    """不存在的设备保留真实工具错误，模型仍收到可关联的失败回执。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "missing", "SIM-999")]),
        AIMessage(content="未取得模拟设备电压。"),
    ]
    result = run_with_mcp(AgentLoop(llm, create_tool_registry()), "查找不存在的设备", stdio_config)
    assert result.status == "failed" and result.error_code == "unresolved_tools"
    message = llm.invoke.call_args.args[0][-1]
    assert message.tool_call_id == "missing" and message.status == "error"
    body = json.loads(message.content)
    assert body["code"] == "mcp_tool_error" and "voltage_v" not in body
    assert stdio_processes[0].returncode is not None


def test_mcp_tool_uses_existing_agent_call_budget(stdio_config, stdio_processes, monkeypatch):
    """预算拒绝未获额度的 MCP 调用，同时生成跳过回执。"""
    from stm32_diagnostic_agent.mcp_client import MCPClient

    async def unexpected_call(*args):
        pytest.fail("超出工具额度时不应调用 MCP Server")

    monkeypatch.setattr(MCPClient, "call_tool", unexpected_call)
    llm = Mock()
    llm.invoke.return_value = AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "budget")])
    result = run_with_mcp(AgentLoop(llm, create_tool_registry(), max_tool_calls=0), "读电压", stdio_config)
    assert result.status == "limit_reached" and result.error_code == "max_tool_calls"
    assert result.tool_calls == 0 and result.trace[0].status == "skipped"
    assert result.messages[-1].tool_call_id == "budget"
    assert stdio_processes[0].returncode is not None


@pytest.mark.parametrize("deadline", ["tool_timeout", "task_timeout"])
def test_real_mcp_wait_obeys_existing_deadline(deadline, stdio_config, stdio_processes, tmp_path, monkeypatch):
    """让真实 MCP 工具等待，验证任务和工具预算均可限制该次等待。"""
    active = []
    call_tool = MCPClient.call_tool

    async def observe_call(self, *args, **kwargs):
        active.append((asyncio.current_task(), threading.current_thread()))
        return await call_tool(self, *args, **kwargs)

    monkeypatch.setattr(MCPClient, "call_tool", observe_call)
    script = tmp_path / "slow_mcp.py"
    script.write_text(
        "import asyncio\n"
        "from mcp.server import MCPServer\n"
        "server = MCPServer('slow-test')\n"
        "@server.tool()\n"
        "async def read_voltage(device_id: str) -> str:\n"
        "    await asyncio.sleep(30)\n"
        "    return 'late'\n"
        "server.run()\n",
        encoding="utf-8",
    )
    def next_model_message(messages, tools):
        if deadline == "task_timeout":
            execution = current_execution()
            execution.deadline = execution.clock() + 0.3
        return AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "timeout")])

    llm = Mock()
    llm.invoke.side_effect = next_model_message
    settings = ExecutionSettings(tool_timeout=0.3 if deadline == "tool_timeout" else 10)
    config = StdioConfig(cwd=stdio_config.cwd, args=(str(script),))
    result = run_with_mcp(AgentLoop(llm, create_tool_registry(), execution_settings=settings), "读电压", config)
    assert result.status == "limit_reached" and result.error_code == deadline
    assert result.tool_calls == 1 and result.retry_attempts == 0
    assert result.messages[-1].tool_call_id == "timeout"
    assert result.messages[-1].status == "error"
    assert len(active) == 1
    task, thread = active[0]
    assert task.done() and not thread.is_alive()
    assert stdio_processes[0].returncode is not None


def test_task_interrupt_cleans_registry_and_server(stdio_config, stdio_processes):
    """异常或中断展开上下文时回收连接和临时工具。"""
    registry = create_tool_registry()
    llm = Mock()
    llm.invoke.side_effect = KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        run_with_mcp(AgentLoop(llm, registry), "中断", stdio_config)
    assert registry.contains("read_voltage") and not registry.contains(MCP_NAMES[1])
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_native_cli_mcp_flag_and_default_routes_without_real_llm(
    stdio_config, stdio_processes, monkeypatch, capsys,
):
    """显式启用走真实 MCP，默认模式仍走原有本地工具且不启动 MCP。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "mcp")]),
        AIMessage(content="通过 MCP 读到模拟电压 2.8 V"),
        AIMessage(content="", tool_calls=[tool_call("read_voltage", "local")]),
        AIMessage(content="本地模拟电压 2.8 V"),
    ]
    monkeypatch.setattr(cli, "LLMClient", lambda _: llm)
    monkeypatch.setattr(cli, "load_settings", Mock())
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    assert cli.main(["通过 MCP 读取电压", "--mcp", "stdio"]) == 0
    mcp_output = json.loads(capsys.readouterr().out)
    assert mcp_output["tool_results"][0]["mcp_source"]["tool"] == "read_voltage"
    assert mcp_output["tool_results"][0]["voltage_v"] == 2.8
    assert cli.main(["本地读取电压"]) == 0
    local_output = json.loads(capsys.readouterr().out)
    assert local_output["tool_results"][0]["voltage_v"] == 2.8
    assert "mcp_source" not in local_output["tool_results"][0]
    assert [item for item in llm.invoke.call_args.kwargs["tools"] if item.name.startswith("mcp_")] == []
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None
