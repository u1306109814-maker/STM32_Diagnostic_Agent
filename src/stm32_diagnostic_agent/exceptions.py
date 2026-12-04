"""定义配置及 LLM 边界异常；对外消息不包含密钥或供应商原始响应。"""


class ConfigurationError(ValueError):
    """环境变量缺失、格式错误或配置文件无法读取。"""


class LLMError(RuntimeError):
    """模型客户端创建或请求失败；code 提供稳定的错误分类。"""

    def __init__(self, message: str, *, code: str) -> None:
        """接收安全错误消息及分类码；构造异常，不保存原始 SDK 异常。"""
        super().__init__(message)
        self.code = code
