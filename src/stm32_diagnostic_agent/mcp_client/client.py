"""封装单个 MCP 连接的生命周期、分页和协议操作，保留 SDK 类型。"""

import asyncio
from collections.abc import Awaitable, Callable
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
import math
import os
from pathlib import Path
import sys
from typing import Any, Protocol, Self
from urllib.parse import urlsplit

import anyio
import httpx2
from mcp import Client, InputRequiredRoundsExceededError, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.types import (
    CONNECTION_CLOSED,
    REQUEST_TIMEOUT,
    CallToolResult,
    GetPromptResult,
    Implementation,
    Prompt,
    ReadResourceResult,
    Resource,
    ResourceTemplate,
    ServerCapabilities,
    Tool,
)
from pydantic import ValidationError

from stm32_diagnostic_agent.mcp_client.diagnostics import safe_sdk_diagnostics


class ClientError(RuntimeError):
    """对调用方公开的已脱敏客户端错误。"""


class ConnectionError(ClientError):
    """传输无法建立、已经断开或处于非法生命周期状态。"""


class RequestTimeout(ClientError):
    """连接协商或协议调用超时。"""


class ProtocolError(ClientError):
    """远端拒绝请求或 SDK 无法解析协议响应。"""

    def __init__(self, message: str, code: int | None = None) -> None:
        """保留协议错误码，只使用本地生成的错误说明。"""
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class StdioConfig:
    """使用当前解释器启动模块，env 只包含明确提供的额外变量。"""

    cwd: str | Path | None = None
    env: dict[str, str] | None = field(default=None, repr=False)
    args: tuple[str, ...] = ("-m", "stm32_diagnostic_agent.mcp_server")


@dataclass(frozen=True)
class HTTPConfig:
    """配置本机 Streamable HTTP 的 MCP 端点。"""

    url: str = "http://127.0.0.1:8000/mcp"

    def __post_init__(self) -> None:
        """只接受环回 HTTP 地址和显式端口，拒绝 URL 凭据、查询和片段。"""
        try:
            url = urlsplit(self.url)
            allowed = (
                url.scheme == "http" and url.hostname == "127.0.0.1"
                and url.port and url.username is None and not url.query and not url.fragment
            )
        except ValueError:
            allowed = False
        if not allowed:
            raise ValueError("请使用 http://127.0.0.1:<端口>/mcp 形式的本机 MCP URL。")


@dataclass(frozen=True)
class ServerInfo:
    """保存 SDK 协商出的版本和能力，服务端标识按协议可选。"""

    implementation: Implementation | None
    protocol_version: str
    capabilities: ServerCapabilities


class _Page(Protocol):
    @property
    def next_cursor(self) -> str | None:
        """返回下一页的游标，None 表示已读完。"""
        ...


_TRANSPORT_ERRORS = (
    OSError, httpx2.TransportError, anyio.ClosedResourceError, anyio.BrokenResourceError,
)


def _operation_error(error: Exception) -> ClientError:
    """将 SDK 错误转换为固定说明，不转发服务器原始错误文本。"""
    while isinstance(error, ExceptionGroup) and len(error.exceptions) == 1:
        error = error.exceptions[0]
    code = error.code if isinstance(error, MCPError) else None
    if code == REQUEST_TIMEOUT or isinstance(error, (TimeoutError, httpx2.TimeoutException)):
        return RequestTimeout("MCP 请求超时，未自动重试。")
    if code == CONNECTION_CLOSED or isinstance(error, _TRANSPORT_ERRORS):
        return ConnectionError("MCP 传输连接已中断或不可达。")
    if isinstance(error, InputRequiredRoundsExceededError):
        return ProtocolError("当前 MCP 客户端不处理服务端交互式输入请求。")
    if isinstance(error, ExceptionGroup):
        return ConnectionError("MCP 传输异常。")
    return ProtocolError("MCP 协议请求失败。", code)


class MCPClient:
    """在同一异步任务内连接和关闭，业务调用保留 SDK 结果对象。"""

    def __init__(
        self, config: StdioConfig | HTTPConfig, *, connect_timeout: float = 15, call_timeout: float = 10,
    ) -> None:
        """保存传输配置及以秒为单位的连接和调用时限。"""
        if any(not math.isfinite(value) or value <= 0 for value in (connect_timeout, call_timeout)):
            raise ValueError("MCP 超时必须是有限的正数，单位为秒。")
        self._config = config
        self._connect_timeout = connect_timeout
        self._call_timeout = call_timeout
        self._client: Client | None = None
        self._session_task: asyncio.Task[None] | None = None
        self._stop: asyncio.Event | None = None
        self._owner: asyncio.Task | None = None

    async def _session(self, ready: asyncio.Event, stop: asyncio.Event) -> None:
        """SDK 的 AnyIO 作用域须由同一个任务打开和关闭，不能只把 aclose 移到新任务。"""
        try:
            async with AsyncExitStack() as stack:
                stack.enter_context(safe_sdk_diagnostics())
                async with asyncio.timeout(self._connect_timeout):
                    config = self._config
                    if isinstance(config, StdioConfig):
                        parameters = StdioServerParameters(
                            command=sys.executable, args=list(config.args), cwd=config.cwd, env=config.env,
                        )
                        child_errors = stack.enter_context(open(os.devnull, "w", encoding="utf-8"))
                        transport = stdio_client(parameters, errlog=child_errors)
                    else:
                        http_client = await stack.enter_async_context(httpx2.AsyncClient(
                            trust_env=False, timeout=httpx2.Timeout(self._connect_timeout, read=None),
                        ))
                        transport = streamable_http_client(config.url, http_client=http_client)
                    self._client = await stack.enter_async_context(Client(
                        transport, mode="auto", cache=None, input_required_max_rounds=0,
                    ))
                ready.set()
                await stop.wait()
        finally:
            self._client = None
            ready.set()  # 协商失败时也唤醒 connect，由它读取任务异常。

    async def connect(self) -> Self:
        """打开传输并由 SDK 自动协商，失败时逆序释放已打开的资源。"""
        if self._owner is not None:
            raise ConnectionError("MCP 客户端已连接或正在连接。")
        self._owner = asyncio.current_task()
        ready, stop = asyncio.Event(), asyncio.Event()
        task = asyncio.create_task(self._session(ready, stop))
        try:
            try:
                await ready.wait()
            except asyncio.CancelledError as error:
                if ready.is_set():
                    stop.set()
                else:
                    task.cancel()
                await self._wait_closed(task, error)
                raise
            if task.done():
                task.result()
            self._session_task, self._stop = task, stop
        except TimeoutError:
            raise RequestTimeout("MCP 连接或协商超时。") from None
        except (MCPError, ExceptionGroup) as error:
            raise _operation_error(error) from None
        except ValidationError:
            raise ProtocolError("MCP 协议协商响应无效。") from None
        except (ValueError, *_TRANSPORT_ERRORS):
            raise ConnectionError("无法启动或连接 MCP Server。") from None
        finally:
            if self._session_task is None:
                self._owner = None
        return self

    @staticmethod
    async def _wait_closed(task: asyncio.Task[None], cancelled: asyncio.CancelledError | None = None) -> None:
        """调用方取消时仍等待 SDK 完成清理，保留原取消语义。"""
        with anyio.CancelScope(shield=True):
            while not task.done():
                try:
                    await asyncio.wait({task})
                except asyncio.CancelledError as error:
                    cancelled = cancelled or error
        if cancelled is not None:
            if not task.cancelled() and task.exception() is not None:
                cancelled.add_note("MCP 会话清理时发生异常。")
            raise cancelled
        task.result()

    async def close(self) -> None:
        """关闭 SDK 会话及传输，重复关闭已释放的连接没有额外操作。"""
        if self._owner is None:
            return
        if self._owner is not asyncio.current_task() or self._session_task is None or self._stop is None:
            raise ConnectionError("请在建立连接的异步任务中关闭 MCP 客户端。")
        task, self._session_task = self._session_task, None
        self._stop.set()
        self._stop = None
        self._client = None
        try:
            await self._wait_closed(task)
        except (ExceptionGroup, MCPError, *_TRANSPORT_ERRORS):
            raise ConnectionError("关闭 MCP 连接时传输异常。") from None
        finally:
            self._owner = None

    async def __aenter__(self) -> Self:
        """建立受异步上下文管理的连接。"""
        return await self.connect()

    async def __aexit__(self, exc_type, exc_value, traceback) -> None:
        """退出时关闭连接并保留上下文中已发生的异常。"""
        try:
            await self.close()
        except ConnectionError as cleanup_error:
            if exc_value is None:
                raise
            exc_value.add_note(str(cleanup_error))

    def _connected_client(self) -> Client:
        """返回已连接 SDK 客户端或报告已关闭。"""
        if self._client is None:
            raise ConnectionError("MCP 客户端未连接或已关闭。")
        return self._client

    @property
    def server_info(self) -> ServerInfo:
        """读取已协商的服务器标识、协议版本和能力，无需再发送请求。"""
        client = self._connected_client()
        return ServerInfo(client.server_info, client.protocol_version, client.server_capabilities)

    async def _request[T](self, send: Callable[[], Awaitable[T]]) -> T:
        """为一次协议调用设置时限并转换连接错误与协议错误。"""
        try:
            with safe_sdk_diagnostics():
                async with asyncio.timeout(self._call_timeout):
                    return await send()
        except (
            TimeoutError, MCPError, ValidationError, ExceptionGroup, InputRequiredRoundsExceededError,
            *_TRANSPORT_ERRORS,
        ) as error:
            raise _operation_error(error) from None

    async def _collect[P: _Page, T](
        self, fetch: Callable[..., Awaitable[P]], items: Callable[[P], list[T]],
    ) -> list[T]:
        """在同一个调用时限内读取完整列表，并拒绝循环游标。"""
        async def browse() -> list[T]:
            cursor = None
            seen: set[str] = set()
            results: list[T] = []
            while True:
                page = await fetch(cursor=cursor)
                results.extend(items(page))
                cursor = page.next_cursor
                if cursor is None:
                    return results
                if cursor in seen:
                    raise ProtocolError("MCP 列表返回重复的分页游标。")
                seen.add(cursor)

        return await self._request(browse)

    async def list_tools(self) -> list[Tool]:
        """发现全部工具，保留输入、输出 Schema 及注解。"""
        return await self._collect(self._connected_client().list_tools, lambda page: page.tools)

    async def call_tool(self, name: str, arguments: dict[str, Any] | None = None) -> CallToolResult:
        """使用 SDK 单次请求，禁止在契约不一致后重新发现并重发工具。"""
        client = self._connected_client()

        async def send_once() -> CallToolResult:
            """在 SDK 异常进入应用分类前清理未类型化的校验错误。"""
            try:
                return await client.session.call_tool(name, arguments)
            except RuntimeError:
                # SDK 2.3.0 的会话层使用 RuntimeError 表示输出校验或不支持的交互结果。
                raise ProtocolError("MCP 工具响应无效或需要不受支持的交互。") from None

        return await self._request(send_once)

    async def list_resources(self) -> list[Resource]:
        """发现所有静态资源。"""
        return await self._collect(self._connected_client().list_resources, lambda page: page.resources)

    async def list_resource_templates(self) -> list[ResourceTemplate]:
        """发现所有参数化资源模板。"""
        return await self._collect(
            self._connected_client().list_resource_templates, lambda page: page.resource_templates,
        )

    async def read_resource(self, uri: str) -> ReadResourceResult:
        """按 URI 读取资源并返回 SDK 内容对象。"""
        client = self._connected_client()
        return await self._request(lambda: client.read_resource(uri))

    async def list_prompts(self) -> list[Prompt]:
        """发现所有提示词模板及参数。"""
        return await self._collect(self._connected_client().list_prompts, lambda page: page.prompts)

    async def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> GetPromptResult:
        """按名称和参数获取 SDK 提示词消息。"""
        client = self._connected_client()
        return await self._request(lambda: client.get_prompt(name, arguments))
