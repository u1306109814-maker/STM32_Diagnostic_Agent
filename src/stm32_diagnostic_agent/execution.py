"""Agent 同步执行范围、HTTP 请求预算与单层退避重试。"""

import logging
import math
import random
import ssl
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from email.utils import parsedate_to_datetime
from typing import TypeVar

import httpx
from openai import APIConnectionError, APIStatusError, APITimeoutError

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ErrorKind

logger = logging.getLogger(__name__)
_Response = TypeVar("_Response")


@dataclass(frozen=True)
class Failure:
    """HTTP 层可公开的异常特征及是否适合重试。"""

    kind: ErrorKind
    status_code: int | None = None
    retryable: bool = False
    retry_after: str | None = None


def _permanent_transport_error(error: Exception) -> bool:
    """证书校验、协议错误等已知永久错误不做连接重试。"""
    cause = error
    while cause is not None:
        if isinstance(cause, (ssl.SSLCertVerificationError, httpx.UnsupportedProtocol, httpx.LocalProtocolError)):
            return True
        cause = cause.__cause__
    return False


def request_failure(error: Exception) -> Failure:
    """由 SDK/HTTPX 类型及数字状态码决定请求错误类别。"""
    if isinstance(error, (APITimeoutError, httpx.TimeoutException)):
        return Failure(ErrorKind.TIMEOUT, retryable=True)
    if isinstance(error, (APIStatusError, httpx.HTTPStatusError)):
        status = error.response.status_code
        if status == 401:
            return Failure(ErrorKind.AUTHENTICATION, status)
        if status == 403:
            return Failure(ErrorKind.PERMISSION, status)
        if status == 429:
            return Failure(
                ErrorKind.RATE_LIMIT, status, getattr(error, "code", None) != "insufficient_quota",
                error.response.headers.get("Retry-After"),
            )
        if status == 408:
            return Failure(ErrorKind.TIMEOUT, status, True)
        if 500 <= status < 600:
            return Failure(ErrorKind.SERVER, status, status in (500, 502, 503, 504))
        return Failure(ErrorKind.INVALID_ARGUMENTS if status in (400, 422) else ErrorKind.OTHER, status)
    if isinstance(error, (APIConnectionError, httpx.TransportError)):
        return Failure(ErrorKind.NETWORK, retryable=not _permanent_transport_error(error))
    return Failure(ErrorKind.OTHER)


@dataclass(frozen=True)
class RetryEvent:
    """记录一次实际开始的额外请求及其安全触发原因。"""

    service: str
    attempt: int
    kind: ErrorKind
    delay: float
    status_code: int | None
    original_type: str


class Execution:
    """为单任务维护单调时钟、嵌套工具截止时间和请求计数。"""

    def __init__(
        self, settings: ExecutionSettings, *, clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep, random_value: Callable[[], float] = random.random,
        wall_time: Callable[[], float] = time.time,
        retry_llm: bool = True,
        on_retry: Callable[[RetryEvent], None] | None = None,
        admit_request: Callable[[], None] | None = None,
    ) -> None:
        """接受可注入的时钟、等待和随机源，构造时开始计时。"""
        self.settings = settings
        self.clock, self.sleep, self.random_value, self.wall_time = clock, sleep, random_value, wall_time
        self.started = clock()
        self.deadline = self.started + settings.task_timeout
        self.tool_deadline: float | None = None
        self.retry_llm = retry_llm
        self.on_retry = on_retry
        self.admit_request = admit_request
        self.control = None
        self.request_attempts = 0
        self.model_request_attempts = 0
        self.report_model_calls = 0
        self.retries: list[RetryEvent] = []

    def remaining(self) -> float:
        """返回当前可用秒数，截止时间已到则抛出对应预算异常。"""
        if self.control is not None:
            self.control.check()
        now = self.clock()
        if now >= self.deadline:
            raise BudgetExceeded("task_timeout")
        if self.tool_deadline is not None:
            if now >= self.tool_deadline:
                raise BudgetExceeded("tool_timeout")
            return min(self.deadline, self.tool_deadline) - now
        return self.deadline - now

    @contextmanager
    def tool(self) -> Iterator[None]:
        """为当前同步工具设置截止时间，嵌套 HTTP 调用共享更小预算。"""
        self.remaining()
        previous = self.tool_deadline
        deadline = self.clock() + self.settings.tool_timeout
        self.tool_deadline = deadline if previous is None else min(deadline, previous)
        try:
            yield
        finally:
            self.tool_deadline = previous


_CURRENT: ContextVar[Execution | None] = ContextVar("agent_execution", default=None)
execution_control: ContextVar = ContextVar("agent_execution_control", default=None)


class ExecutionStopped(BaseException):
    """Unwind graph execution without producing a tool failure or retry."""


@contextmanager
def execution_scope(execution: Execution) -> Iterator[Execution]:
    """在当前同步任务中绑定执行范围，结束后恢复原上下文。"""
    token = _CURRENT.set(execution)
    try:
        yield execution
    finally:
        _CURRENT.reset(token)


def current_execution() -> Execution | None:
    """返回当前作用域，供 Agent 和报告共享任务截止时间。"""
    return _CURRENT.get()


def retry_after_seconds(value: str | None, wall_time: Callable[[], float] = time.time) -> float:
    """解析 Retry-After 秒数或 HTTP 日期，非法头值按无提示处理。"""
    if value is None:
        return 0
    try:
        seconds = float(value)
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            seconds = date.timestamp() - wall_time() if date.tzinfo is not None else 0
        except (ValueError, TypeError, OverflowError, OSError):
            return 0
    return max(0, seconds) if math.isfinite(seconds) else 0


def request_with_retry(service: str, timeout: float, request: Callable[[float | None], _Response]) -> _Response:
    """仅供无业务副作用的模型请求使用。单次尝试传入收紧后的传输超时。"""
    execution = current_execution()
    if execution is None:
        return request(None)
    policy = execution.settings
    max_retries = 0 if service == "llm" and not execution.retry_llm else policy.max_retries
    event = None
    for attempt in range(1, max_retries + 2):
        remaining = execution.remaining()
        if execution.admit_request is not None:
            execution.admit_request()
        execution.request_attempts += 1
        execution.model_request_attempts += service == "llm"
        if event is not None:
            execution.retries.append(event)
            if execution.on_retry is not None:
                execution.on_retry(event)
            logger.info("请求重试 service=%s attempt=%d kind=%s delay=%.3fs",
                        service, attempt, event.kind, event.delay)
        try:
            return request(min(timeout, remaining))
        except Exception as error:
            failure = request_failure(error)
            if not failure.retryable or attempt > max_retries:
                raise
            base = policy.retry_base_delay * 2 ** (attempt - 1)
            delay = min(policy.retry_max_delay, base * (1 + policy.retry_jitter * execution.random_value()))
            delay = max(delay, retry_after_seconds(failure.retry_after, execution.wall_time))
            # 等不起服务端要求的间隔时交还原错误，不提前发请求。
            if delay > policy.retry_max_delay or delay >= execution.remaining():
                raise
            event = RetryEvent(service, attempt + 1, failure.kind, delay, failure.status_code, type(error).__name__)
            if delay:
                execution.sleep(delay)
    raise AssertionError("请求尝试循环未返回结果")
