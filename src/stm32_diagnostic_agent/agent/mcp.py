"""为单次原生同步 Agent 任务接入 MCP 工具及控制连接生命周期。"""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import TimeoutError as FutureTimeoutError
from contextlib import AsyncExitStack, asynccontextmanager, contextmanager
from threading import Event

from anyio.from_thread import BlockingPortal, start_blocking_portal
from langchain_core.tools import BaseTool
from mcp.types import CallToolResult

from stm32_diagnostic_agent.agent.loop import AgentLoop, AgentResult
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ErrorKind, RequestError
from stm32_diagnostic_agent.execution import Execution, current_execution, execution_scope
from stm32_diagnostic_agent.mcp_client.adapter import registered_mcp_tools
from stm32_diagnostic_agent.mcp_client.client import (
    ConnectionError, HTTPConfig, MCPClient, ProtocolError, RequestTimeout, StdioConfig,
)
from stm32_diagnostic_agent.tools.registry import ToolRegistry


async def _bounded[T](execution: Execution, operation: Callable[[], Awaitable[T]]) -> T:
    """在异步侧检查原预算，并按触发的截止时间分类超时。"""
    remaining = execution.remaining()
    tool_deadline = execution.tool_deadline
    code = "tool_timeout" if tool_deadline is not None and tool_deadline < execution.deadline else "task_timeout"
    timer = asyncio.timeout(remaining)
    try:
        async with timer:
            return await operation()
    except TimeoutError:
        # 事件循环定时器可在单调时钟的一个精度单位之内提前触发。
        if timer.expired():
            raise BudgetExceeded(code) from None
        raise


@asynccontextmanager
async def _connection(client: MCPClient, execution: Execution) -> AsyncIterator[MCPClient]:
    """在任务剩余时间内完成协商，退出时完成连接清理。"""
    async with AsyncExitStack() as stack:
        yield await _bounded(execution, lambda: stack.enter_async_context(client))


def _with_remaining[T](portal: BlockingPortal, execution: Execution, operation: Callable[[], Awaitable[T]]) -> T:
    """将异步操作交给同一事件循环，等待结束或撤销未完成的调用。"""
    finished = Event()

    async def run() -> T:
        try:
            return await _bounded(execution, operation)
        finally:
            finished.set()

    pending = portal.start_task_soon(run)
    try:
        if execution.control is None:
            return pending.result()
        while True:
            try:
                return pending.result(timeout=0.1)
            except FutureTimeoutError:
                if pending.done():
                    return pending.result()
                execution.control.check()
    except FutureCancelledError:
        # Portal 将协程取消映射为 Future 取消，不能让 Agent 将其捕获为普通工具失败。
        raise asyncio.CancelledError from None
    finally:
        if not pending.done() and pending.cancel():
            # Future 立即标记取消，协程可能仍在清理；退出前不能关闭共用的会话。
            finished.wait()


@contextmanager
def open_mcp_tools(
    registry: ToolRegistry, config: StdioConfig | HTTPConfig, execution: Execution,
) -> Iterator[list[BaseTool]]:
    """用调用方的预算和注册表管理一次 MCP 连接，退出时撤销临时工具。"""
    try:
        with start_blocking_portal(name="stm32-mcp-agent") as portal:
            client = MCPClient(config)
            with portal.wrap_async_context_manager(_connection(client, execution)):
                tools = _with_remaining(portal, execution, client.list_tools)

                def call(name: str, arguments: dict) -> CallToolResult:
                    """在当前工具的剩余预算内通过已建立的 MCP 连接调用。"""
                    return _with_remaining(portal, execution, lambda: client.call_tool(name, arguments))

                with registered_mcp_tools(registry, tools, call) as registered:
                    yield [registry.get(name) for name in registered]
    except (RequestTimeout, TimeoutError):
        execution.remaining()
        raise RequestError("MCP 连接或发现超时。", code="mcp_setup_timeout", kind=ErrorKind.TIMEOUT) from None
    except ConnectionError:
        raise RequestError("MCP 连接建立或关闭失败。", code="mcp_connection", kind=ErrorKind.NETWORK) from None
    except ProtocolError:
        raise RequestError("MCP 连接或发现发生协议错误。", code="mcp_protocol") from None


def run_with_mcp(agent: AgentLoop, task: str, config: StdioConfig | HTTPConfig) -> AgentResult:
    """用任务级连接发现并临时注册工具，复用原 Agent 循环和执行预算。"""
    execution = current_execution() or Execution(agent.execution_settings, clock=agent.clock)
    with execution_scope(execution), open_mcp_tools(agent.registry, config, execution):
        return agent.run(task)
