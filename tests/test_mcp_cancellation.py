"""真实 stdio 连接和同步 Portal 的取消边界。"""

import asyncio
import json
import threading
from unittest.mock import Mock

import anyio
from anyio.from_thread import BlockingPortal
from langchain_core.messages import AIMessage
from mcp.client import stdio
from mcp.client.session import ClientSession
import pytest

from stm32_diagnostic_agent.agent.loop import AgentLoop
from stm32_diagnostic_agent.agent.mcp import run_with_mcp
from stm32_diagnostic_agent.mcp_client import MCPClient, StdioConfig
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from tests.test_mcp_agent import MCP_NAMES, stdio_config, tool_call
from tests.test_mcp_client import custom_stdio, run_async, stdio_processes


def test_cancel_handshake_releases_resources(tmp_path, run_async, stdio_processes):
    """收到真实协商请求后取消，确认已打开的管道和进程释放，清空连接状态。"""
    script = tmp_path / "handshake.py"
    script.write_text(
        "import sys, pathlib\n"
        "sys.stdin.readline()\n"
        "pathlib.Path('received').touch()\n"
        "sys.stdin.read()\n", encoding="utf-8",
    )

    async def check():
        baseline = asyncio.all_tasks()
        client = MCPClient(StdioConfig(cwd=tmp_path, args=(str(script),)))
        task = asyncio.create_task(client.connect())
        try:
            async with asyncio.timeout(10):
                while not (tmp_path / "received").exists():
                    await asyncio.sleep(0.01)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert task.cancelled()
        assert client._owner is client._session_task is client._client is None
        assert asyncio.all_tasks() == baseline

    run_async(check())
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_cancel_active_tool_preserves_shared_session(custom_stdio, run_async, stdio_processes):
    """并发查询确认服务端已开始慢调用，取消该调用后仍能使用同一会话。"""
    async def check():
        baseline = asyncio.all_tasks()
        async with MCPClient(custom_stdio) as client:
            task = asyncio.create_task(client.call_tool("slow"))
            try:
                async with asyncio.timeout(5):
                    while True:
                        state = await client.call_tool("inspect_state")
                        if json.loads(state.content[0].text)["count"]:
                            break
            finally:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            assert task.cancelled()
            state = await client.call_tool("inspect_state")
            assert json.loads(state.content[0].text)["count"] == 1
            assert stdio_processes[0].returncode is None
        assert asyncio.all_tasks() == baseline

    run_async(check())
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_cancel_during_stdio_shutdown(monkeypatch, run_async, stdio_processes):
    """关闭 stdin 后、等待子进程退出时取消调用方，退出前仍须完成回收。"""
    wait = stdio._wait_for_process_exit
    finished = []

    async def check():
        baseline = asyncio.all_tasks()

        async def owner():
            async with MCPClient(StdioConfig()):
                pass

        async def cancel_while_waiting(process, timeout):
            if not finished:
                task.cancel()
            result = await wait(process, timeout)
            finished.append(result)
            return result

        monkeypatch.setattr(stdio, "_wait_for_process_exit", cancel_while_waiting)
        task = asyncio.create_task(owner())
        with pytest.raises(asyncio.CancelledError):
            await task
        assert asyncio.all_tasks() == baseline
        assert finished and finished[-1]

    run_async(check())
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_portal_task_cancel_propagates_through_agent(monkeypatch, stdio_config, stdio_processes):
    """从 Portal 循环取消实际 SDK 调用，禁止将取消交给模型当作普通失败继续处理。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "cancel")]),
        AIMessage(content="unexpected"),
    ]
    registry = create_tool_registry()
    original = ClientSession.call_tool
    calls = []

    async def cancel_call(self, *args, **kwargs):
        task = asyncio.current_task()
        calls.append((task, threading.current_thread()))
        asyncio.get_running_loop().call_soon(task.cancel)
        return await original(self, *args, **kwargs)

    monkeypatch.setattr(ClientSession, "call_tool", cancel_call)
    with pytest.raises(asyncio.CancelledError):
        run_with_mcp(AgentLoop(llm, registry), "取消电压查询", stdio_config)
    assert llm.invoke.call_count == len(calls) == 1
    task, thread = calls[0]
    assert task.done() and not thread.is_alive()
    assert not registry.contains(MCP_NAMES[1])
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None


def test_interrupt_wait_drains_call_before_close(monkeypatch, stdio_config, stdio_processes):
    """同步等待被打断时，已取消调用的异步清理仍需使用原会话。"""
    entered = threading.Event()
    order = []
    close = MCPClient.close
    start = BlockingPortal.start_task_soon

    async def wait_for_cancel(self, *args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            with anyio.CancelScope(shield=True):
                await self.list_tools()
                order.append("drained")

    async def record_close(self):
        order.append("close")
        await close(self)

    def interrupt():
        assert entered.wait(5)
        raise KeyboardInterrupt

    def interrupt_next_wait(self, *args, **kwargs):
        monkeypatch.setattr(BlockingPortal, "start_task_soon", start)
        pending = start(self, *args, **kwargs)
        monkeypatch.setattr(pending, "result", interrupt)
        return pending

    def model(*args, **kwargs):
        monkeypatch.setattr(BlockingPortal, "start_task_soon", interrupt_next_wait)
        return AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "interrupt")])

    monkeypatch.setattr(MCPClient, "call_tool", wait_for_cancel)
    monkeypatch.setattr(MCPClient, "close", record_close)
    llm = Mock()
    llm.invoke.side_effect = model
    with pytest.raises(KeyboardInterrupt):
        run_with_mcp(AgentLoop(llm, create_tool_registry()), "中断", stdio_config)
    assert order == ["drained", "close"]
    assert len(stdio_processes) == 1 and stdio_processes[0].returncode is not None
