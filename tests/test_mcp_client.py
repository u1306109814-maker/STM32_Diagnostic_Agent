"""通过真实 stdio 和本机 HTTP 验证 MCP 客户端、超时及清理。"""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
import re
import socket
import subprocess
import sys
from types import SimpleNamespace

import httpx2
from mcp import Client
from mcp.client import stdio
from mcp.types import INVALID_PARAMS
import pytest

from stm32_diagnostic_agent.mcp_client import (
    ConnectionError, HTTPConfig, MCPClient, ProtocolError, RequestTimeout, StdioConfig,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIM_DEVICE = {"device_id": "SIM-002"}
READINGS = {
    "get_device_status": {"status": "fault"},
    "read_voltage": {"voltage_v": 2.8, "unit": "V"},
    "read_temperature": {"temperature_c": 87.6, "unit": "°C"},
    "get_fault_code": {"fault_code": "MOCK_OVERTEMP"},
}
ORIGINAL_CONNECT = socket.socket.connect
ORIGINAL_CONNECT_EX = socket.socket.connect_ex


@pytest.fixture(scope="module")
def run_async():
    """在网络封锁生效前创建事件循环的本机自唤醒通道。"""
    with asyncio.Runner() as runner:
        yield runner.run


@pytest.fixture
def stdio_processes(monkeypatch):
    """记录 SDK 启动的真实子进程，检查退出后没有遗留进程。"""
    processes = []
    spawn = stdio._create_platform_compatible_process

    async def record_process(*args, **kwargs):
        process = await spawn(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(stdio, "_create_platform_compatible_process", record_process)
    return processes


@pytest.fixture
def allow_local_endpoint(monkeypatch):
    """只放行本测试实际使用的环回端口，继续拒绝外部网络。"""
    def allow(port):
        def connect(sock, address):
            assert address == ("127.0.0.1", port)
            return ORIGINAL_CONNECT(sock, address)

        def connect_ex(sock, address):
            assert address == ("127.0.0.1", port)
            return ORIGINAL_CONNECT_EX(sock, address)

        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket.socket, "connect_ex", connect_ex)

    return allow


@asynccontextmanager
async def http_server(allow_local_endpoint):
    """等待真实 Server CLI 报告系统分配的端口，退出时回收进程。"""
    process = await asyncio.create_subprocess_exec(
        sys.executable, "-m", "stm32_diagnostic_agent.mcp_server",
        "--transport", "streamable-http", "--port", "0",
        cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
    )
    try:
        async with asyncio.timeout(15):
            while line := await process.stderr.readline():
                match = re.search(rb"http://127\.0\.0\.1:(\d+)", line)
                if b"Uvicorn running" in line and match:
                    port = int(match[1])
                    break
            else:
                pytest.fail("本机 MCP HTTP Server 未报告就绪。")
        allow_local_endpoint(port)
        yield HTTPConfig(f"http://127.0.0.1:{port}/mcp")
    finally:
        if process.returncode is None:
            process.terminate()
        await asyncio.wait_for(process.wait(), timeout=10)


async def check_diagnosis(client):
    """验证两种传输使用同一套真实设备工具、资源和提示词。"""
    tools = await client.list_tools()
    assert [tool.name for tool in tools] == list(READINGS)
    info = client.server_info
    assert info.implementation.name == "stm32-mock-devices"
    assert info.protocol_version == "2026-07-28"
    assert info.capabilities.tools is not None
    assert info.capabilities.resources is not None
    assert info.capabilities.prompts is not None
    for tool in tools:
        assert tool.input_schema["required"] == ["device_id"]
        assert tool.output_schema["properties"]["simulated"]["const"] is True
        assert tool.annotations.read_only_hint is True
        result = await client.call_tool(tool.name, SIM_DEVICE)
        assert result.is_error is False
        assert result.structured_content == {**SIM_DEVICE, "simulated": True, **READINGS[tool.name]}
        assert json.loads(result.content[0].text) == result.structured_content

    resources = await client.list_resources()
    assert [str(resource.uri) for resource in resources] == ["stm32://manual/diagnosis"]
    templates = await client.list_resource_templates()
    assert [template.uri_template for template in templates] == ["stm32://devices/{device_id}/snapshot"]
    snapshot = await client.read_resource("stm32://devices/SIM-002/snapshot")
    assert json.loads(snapshot.contents[0].text)["voltage_v"] == 2.8
    assert json.loads(snapshot.contents[0].text)["simulated"] is True
    assert [prompt.name for prompt in await client.list_prompts()] == ["diagnose_device", "analyze_serial_log"]
    prompt = await client.get_prompt("diagnose_device", {**SIM_DEVICE, "symptom": "RX timeout"})
    assert json.loads(prompt.messages[1].content.text) == {**SIM_DEVICE, "symptom": "RX timeout"}


def test_actual_stdio_client(run_async, stdio_processes):
    """实测 stdio 调用、退出后的使用限制和子进程回收。"""
    async def check():
        async with MCPClient(StdioConfig(cwd=PROJECT_ROOT)) as client:
            await check_diagnosis(client)
        with pytest.raises(ConnectionError, match="未连接或已关闭"):
            await client.list_tools()
        await client.close()

    run_async(check())
    assert len(stdio_processes) == 1
    assert stdio_processes[0].returncode is not None


def test_actual_streamable_http_client(run_async, allow_local_endpoint, monkeypatch):
    """实测 HTTP CLI、连接池关闭及服务退出后的端口状态。"""
    clients = []
    create_http_client = httpx2.AsyncClient

    def record_client(**options):
        client = create_http_client(**options)
        clients.append(client)
        return client

    monkeypatch.setattr(httpx2, "AsyncClient", record_client)

    async def check():
        async with http_server(allow_local_endpoint) as config:
            async with MCPClient(config) as client:
                await check_diagnosis(client)
            assert clients[0].is_closed
        with pytest.raises(ConnectionError):
            await MCPClient(config, connect_timeout=3).connect()
        assert clients[-1].is_closed

    run_async(check())


def test_tool_failures_keep_sdk_results_and_protocol_errors_are_distinct(run_async):
    """未知工具、非法参数和设备不存在保留 is_error，资源错误保留协议码。"""
    async def check():
        async with MCPClient(StdioConfig(cwd=PROJECT_ROOT)) as client:
            for name, arguments, message in [
                ("missing_tool", SIM_DEVICE, "Unknown tool"),
                ("read_voltage", {"device_id": "INVALID"}, "String should match pattern"),
                ("read_voltage", {"device_id": "SIM-999"}, "模拟设备不存在"),
            ]:
                result = await client.call_tool(name, arguments)
                assert result.is_error is True
                assert result.structured_content is None
                assert message in result.content[0].text
            with pytest.raises(ProtocolError) as error:
                await client.read_resource("stm32://devices/SIM-999/snapshot")
            assert error.value.code == INVALID_PARAMS
            assert "SIM-999" not in str(error.value)

    run_async(check())


def test_stdio_spawn_failure_is_sanitized(tmp_path, run_async):
    """启动失败返回连接错误，客户端仍处于未连接状态。"""
    async def check():
        client = MCPClient(StdioConfig(cwd=tmp_path / "missing-private-path"))
        with pytest.raises(ConnectionError) as error:
            await client.connect()
        assert "missing-private-path" not in str(error.value)
        with pytest.raises(ConnectionError, match="未连接或已关闭"):
            await client.list_tools()

    run_async(check())


def test_discover_timeout_reaps_stdio_process(tmp_path, run_async, stdio_processes):
    """未完成协议发现的进程在连接超时后被 SDK 回收。"""
    async def check():
        config = StdioConfig(cwd=tmp_path, args=("-c", "import time; time.sleep(30)"))
        with pytest.raises(RequestTimeout, match="连接或协商超时"):
            await MCPClient(config, connect_timeout=1).connect()

    run_async(check())
    assert len(stdio_processes) == 1
    assert stdio_processes[0].returncode is not None


@pytest.fixture
def custom_stdio(tmp_path):
    """启动只用于故障注入的本地 Server，记录调用并可主动模拟断开。"""
    script = tmp_path / "test_mcp_peer.py"
    script.write_text(
        "import asyncio, os\n"
        "from mcp.server import MCPServer\n"
        "server = MCPServer('test-peer')\n"
        "count = 0\n"
        "@server.tool()\n"
        "async def slow() -> dict:\n"
        "    global count\n"
        "    count += 1\n"
        "    await asyncio.sleep(30)\n"
        "    return {'count': count}\n"
        "@server.tool()\n"
        "def inspect_state() -> dict:\n"
        "    return {'count': count, 'explicit': os.getenv('EXPLICIT_TEST_MARKER'),"
        " 'secret_present': 'TEST_PRIVATE_TOKEN' in os.environ,"
        " 'cwd': os.getcwd()}\n"
        "@server.tool()\n"
        "def disconnect() -> dict:\n"
        "    os._exit(8)\n"
        "server.run()\n",
        encoding="utf-8",
    )
    return StdioConfig(cwd=tmp_path, env={"EXPLICIT_TEST_MARKER": "passed"}, args=(str(script),))


def test_tool_timeout_does_not_retry_and_stdio_remains_usable(
    custom_stdio, run_async, stdio_processes, monkeypatch,
):
    """超时只执行一次，连接仍可查询，并验证子进程环境和工作目录。"""
    monkeypatch.setenv("TEST_PRIVATE_TOKEN", "parent-only")

    async def check():
        async with MCPClient(custom_stdio, call_timeout=0.5) as client:
            await client.list_tools()
            with pytest.raises(RequestTimeout, match="未自动重试"):
                await client.call_tool("slow")
            result = await client.call_tool("inspect_state")
            assert result.is_error is False
            assert json.loads(result.content[0].text) == {
                "count": 1, "explicit": "passed", "secret_present": False, "cwd": str(custom_stdio.cwd),
            }

    run_async(check())
    assert stdio_processes[0].returncode is not None


def test_server_disconnect_and_exception_cleanup(custom_stdio, run_async, stdio_processes):
    """服务异常退出时返回连接错误，退出上下文后完成进程回收。"""
    async def check():
        client = MCPClient(custom_stdio)
        with pytest.raises(ConnectionError, match="中断"):
            async with client:
                await client.call_tool("disconnect")
        with pytest.raises(ConnectionError, match="未连接或已关闭"):
            await client.list_tools()

    run_async(check())
    assert stdio_processes[0].returncode == 8


def test_context_body_error_still_reaps_server(run_async, stdio_processes):
    """调用方异常时仍然关闭连接，并保留原异常。"""
    async def check():
        with pytest.raises(ValueError, match="body-error"):
            async with MCPClient(StdioConfig(cwd=PROJECT_ROOT)):
                raise ValueError("body-error")

    run_async(check())
    assert stdio_processes[0].returncode is not None


@pytest.mark.parametrize(("method", "attribute"), [
    ("list_tools", "tools"),
    ("list_resources", "resources"),
    ("list_resource_templates", "resource_templates"),
    ("list_prompts", "prompts"),
])
def test_discovery_follows_sdk_cursor(method, attribute, run_async, monkeypatch):
    """验证所有发现接口都按 SDK 游标收集完整结果。"""
    cursors = []

    async def paginated_page(self, *, cursor=None):
        cursors.append(cursor)
        if cursor is None:
            return SimpleNamespace(next_cursor="page-two", **{attribute: [1]})
        return SimpleNamespace(next_cursor=None, **{attribute: [2]})

    monkeypatch.setattr(Client, method, paginated_page)

    async def check():
        async with MCPClient(StdioConfig(cwd=PROJECT_ROOT)) as client:
            assert await getattr(client, method)() == [1, 2]

    run_async(check())
    assert cursors == [None, "page-two"]


def test_discovery_rejects_repeated_cursor(run_async, monkeypatch):
    """服务返回循环游标时终止发现，避免无止境请求。"""
    async def repeated_page(self, *, cursor=None):
        return SimpleNamespace(next_cursor="loop", tools=[])

    monkeypatch.setattr(Client, "list_tools", repeated_page)

    async def check():
        async with MCPClient(StdioConfig(cwd=PROJECT_ROOT)) as client:
            with pytest.raises(ProtocolError, match="重复"):
                await client.list_tools()

    run_async(check())
