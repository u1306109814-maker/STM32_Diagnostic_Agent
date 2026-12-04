"""读取环境变量及可选 .env，并用 Pydantic 校验；导入模块不会读取配置。"""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, ValidationError
from pydantic import field_validator

from stm32_diagnostic_agent.exceptions import ConfigurationError


class LLMSettings(BaseModel):
    """LLM 配置；密钥隐藏于 repr，超时单位为秒，基地址需显式提供。"""

    model_config = ConfigDict(hide_input_in_errors=True, frozen=True)

    api_key: SecretStr = Field(repr=False)
    base_url: HttpUrl
    model: str = Field(min_length=1)
    timeout: float = Field(default=30.0, gt=0, allow_inf_nan=False)

    @field_validator("api_key")
    @classmethod
    def validate_api_key(cls, value: SecretStr) -> SecretStr:
        """校验输入密钥非空且无首尾空白；返回原 SecretStr，不输出密钥。"""
        secret = value.get_secret_value()
        if not secret.strip() or secret != secret.strip():
            raise ValueError("API Key 不能为空或包含首尾空白")
        return value

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """去除模型名称首尾空白；返回非空模型标识，否则报错。"""
        value = value.strip()
        if not value:
            raise ValueError("模型名称不能为空")
        return value

    @field_validator("base_url")
    @classmethod
    def validate_base_url(cls, value: HttpUrl) -> HttpUrl:
        """拒绝包含凭据、查询参数或片段的基地址；返回 HTTP/HTTPS URL。"""
        if value.username or value.password or value.query is not None or value.fragment is not None:
            raise ValueError("基地址不能包含凭据、查询参数或片段")
        return value


def load_settings(env_file: str | Path | None = ".env") -> LLMSettings:
    """读取指定 .env（默认当前目录），再由进程环境覆盖；返回校验后的配置。

    env_file=None 时仅读进程环境。文件不存在时允许仅使用环境变量；
    文件读取失败或配置不合法时抛出 ConfigurationError，不回显输入值。
    """
    values = {}
    if env_file is not None:
        path = Path(env_file)
        try:
            if path.exists():
                # 禁止插值，密钥中的 ${...} 应作为原始字符读取。
                # 显式打开文件，避免解析库将目录等不可读路径当成空配置。
                with path.open(encoding="utf-8") as stream:
                    values.update(dotenv_values(stream=stream, interpolate=False))
        except (OSError, UnicodeError):
            raise ConfigurationError("无法读取环境配置文件，请检查路径、权限和 UTF-8 编码") from None

    fields = {
        "api_key": "LLM_API_KEY",
        "base_url": "LLM_BASE_URL",
        "model": "LLM_MODEL",
        "timeout": "LLM_TIMEOUT",
    }
    config = {}
    for field, variable in fields.items():
        if variable in os.environ:
            config[field] = os.environ[variable]
        elif variable in values:
            config[field] = values[variable]
    try:
        return LLMSettings.model_validate(config)
    except ValidationError as error:
        # 不输出 ValidationError 原文或 errors() 的 input 字段。
        invalid = sorted({fields[item["loc"][0]] for item in error.errors()})
        raise ConfigurationError("配置缺失或格式不合法：" + "、".join(invalid)) from None
