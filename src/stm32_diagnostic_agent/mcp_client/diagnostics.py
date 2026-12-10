"""限制应用侧 MCP 会话的 SDK 日志正文，保留协议错误分类。"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
import logging


_ACTIVE = ContextVar("project_mcp_diagnostics", default=False)
_SDK_LOGGERS = (
    "mcp.client.stdio", "mcp.client.streamable_http", "mcp.shared.jsonrpc_dispatcher", "client", "httpx2",
)


def _filter_record(record: logging.LogRecord) -> logging.LogRecord | bool:
    """在本应用的会话中屏蔽原始 SDK 内容，警告和错误只留级别及固定说明。"""
    if not _ACTIVE.get():
        return True
    if record.levelno < logging.WARNING:
        return False
    return logging.LogRecord(record.name, record.levelno, "", 0, "MCP SDK 诊断已隐藏原文。", (), None)


@contextmanager
def safe_sdk_diagnostics() -> Iterator[None]:
    """按当前任务限定日志投影，SDK 创建的传输任务继承此上下文。"""
    for name in _SDK_LOGGERS:
        logging.getLogger(name).addFilter(_filter_record)
    token = _ACTIVE.set(True)
    try:
        yield
    finally:
        _ACTIVE.reset(token)
