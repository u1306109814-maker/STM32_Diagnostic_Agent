"""公开安全错误分类，避免保留供应商原始响应及凭据。"""

from enum import StrEnum


class ErrorKind(StrEnum):
    """可用于决策的错误类别。历史 code 继续用于现有调用方。"""

    CONFIGURATION = "configuration"
    AUTHENTICATION = "authentication"
    PERMISSION = "permission"
    NETWORK = "network"
    TIMEOUT = "timeout"
    RATE_LIMIT = "rate_limit"
    SERVER = "server"
    INVALID_ARGUMENTS = "invalid_arguments"
    UNKNOWN_TOOL = "unknown_tool"
    STRUCTURED_OUTPUT = "structured_output"
    BUDGET = "budget"
    OTHER = "other"


class ConfigurationError(ValueError):
    """环境变量缺失、格式错误或配置文件无法读取。"""

    kind = ErrorKind.CONFIGURATION


class RequestError(RuntimeError):
    """保存兼容错误码、语义分类和可公开的底层类型、HTTP 状态。"""

    def __init__(
        self, message: str, *, code: str, kind: ErrorKind | None = None,
        original_type: str | None = None, status_code: int | None = None,
        retryable: bool = False, retry_after_seconds: float = 0,
    ) -> None:
        """只存安全消息及诊断字段，不保存请求或响应对象。"""
        super().__init__(message)
        self.code = code
        self.kind = kind or (
            ErrorKind.STRUCTURED_OUTPUT if code.startswith("structured_") else {
                "client_init": ErrorKind.CONFIGURATION, "authentication": ErrorKind.AUTHENTICATION,
                "permission": ErrorKind.PERMISSION, "timeout": ErrorKind.TIMEOUT,
                "connection": ErrorKind.NETWORK, "rate_limit": ErrorKind.RATE_LIMIT,
            }.get(code, ErrorKind.OTHER)
        )
        self.original_type = original_type
        self.status_code = status_code
        self.retryable = retryable
        self.retry_after_seconds = retry_after_seconds


class LLMError(RequestError):
    """模型客户端创建、请求或响应解析失败。"""


class BudgetExceeded(RuntimeError):
    """任务时间、工具时间或 HTTP 请求额度已耗尽。"""

    kind = ErrorKind.BUDGET

    def __init__(self, code: str) -> None:
        """设置用于退出状态和错误回执的预算分类码。"""
        super().__init__({
            "task_timeout": "任务时间预算已耗尽",
            "request_budget": "HTTP 请求额度已耗尽",
        }.get(code, "工具执行时间预算已耗尽"))
        self.code = code
