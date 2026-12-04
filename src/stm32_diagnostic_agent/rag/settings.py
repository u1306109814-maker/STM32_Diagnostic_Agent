"""独立读取 Embedding/Chroma 配置；不复用 LLM 凭据，不在导入时访问 .env。"""

import os
from pathlib import Path

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, ValidationError, field_validator

from stm32_diagnostic_agent.exceptions import ConfigurationError


class EmbeddingProfile(BaseModel):
    """可持久化的模型身份，不包含 API Key 或请求超时等运行参数。"""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    base_url: HttpUrl
    model: str = Field(min_length=1)

    @field_validator("base_url")
    @classmethod
    def validate_url(cls, value: HttpUrl) -> HttpUrl:
        """返回无凭据、查询参数或片段的 HTTP/HTTPS 地址，非法地址报错。"""
        if value.username or value.password or value.query is not None or value.fragment is not None:
            raise ValueError("Embedding 基地址不能包含凭据、查询参数或片段")
        return value

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        """去除模型名称首尾空白并拒绝空值，返回供应商模型标识。"""
        value = value.strip()
        if not value:
            raise ValueError("Embedding 模型名称不能为空")
        return value

    def identity(self) -> dict[str, str]:
        """返回索引使用的安全身份字段；不包含派生设置类中的密钥。"""
        return {"base_url": str(self.base_url).rstrip("/"), "model": self.model}


class EmbeddingSettings(EmbeddingProfile):
    """独立 Embedding 凭据及请求设置；dimension 只校验返回维度，不请求降维。"""

    api_key: SecretStr = Field(repr=False)
    timeout: float = Field(default=60, gt=0, allow_inf_nan=False)
    batch_size: int = Field(default=32, gt=0)
    dimension: int | None = Field(default=None, gt=0)

    @field_validator("api_key")
    @classmethod
    def validate_key(cls, value: SecretStr) -> SecretStr:
        """拒绝空密钥和首尾空白，返回原 SecretStr；不回显输入。"""
        secret = value.get_secret_value()
        if not secret.strip() or secret != secret.strip():
            raise ValueError("Embedding API Key 不能为空或含首尾空白")
        return value


class ChromaSettings(BaseModel):
    """本地存储路径与 Collection 名称；不配置服务器或向量查询接口。"""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    persist_directory: Path = Path("data/chroma_db")
    collection_name: str = Field(default="stm32_knowledge", min_length=3, max_length=63, pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")

    @field_validator("persist_directory", mode="before")
    @classmethod
    def validate_directory(cls, value: str | Path) -> str | Path:
        """拒绝空目录设置，返回原路径；相对路径以当前工作目录解析。"""
        if isinstance(value, str) and not value.strip():
            raise ValueError("Chroma 持久化目录不能为空")
        return value


def load_rag_settings(env_file: str | Path | None = ".env") -> tuple[EmbeddingSettings, ChromaSettings]:
    """读取可选 .env 后用进程变量覆盖，返回两个独立配置对象；错误仅列出变量名。

    env_file=None 时仅读进程变量，不加载或回退到任何 LLM_/OPENAI_ 变量。
    """
    values = {}
    if env_file is not None:
        try:
            path = Path(env_file)
            if path.exists():
                with path.open(encoding="utf-8") as stream:
                    values.update(dotenv_values(stream=stream, interpolate=False))
        except (OSError, UnicodeError):
            raise ConfigurationError("无法读取 RAG 环境配置文件，请检查路径、权限和 UTF-8 编码") from None
    groups = [
        (EmbeddingSettings, {
            "api_key": "EMBEDDING_API_KEY", "base_url": "EMBEDDING_BASE_URL", "model": "EMBEDDING_MODEL",
            "timeout": "EMBEDDING_TIMEOUT", "batch_size": "EMBEDDING_BATCH_SIZE", "dimension": "EMBEDDING_DIMENSION",
        }),
        (ChromaSettings, {"persist_directory": "CHROMA_PERSIST_DIRECTORY", "collection_name": "CHROMA_COLLECTION"}),
    ]
    settings = []
    for schema, fields in groups:
        data = {}
        for field, variable in fields.items():
            if variable in os.environ:
                data[field] = os.environ[variable]
            elif variable in values:
                data[field] = values[variable]
        # 仅可选维度允许空配置表示自动发现；必填项空值仍需校验失败。
        if data.get("dimension") in (None, ""):
            data.pop("dimension", None)
        try:
            settings.append(schema.model_validate(data))
        except ValidationError as error:
            names = sorted({fields[item["loc"][0]] for item in error.errors()})
            raise ConfigurationError("RAG 配置缺失或格式不合法：" + "、".join(names)) from None
    return settings[0], settings[1]
