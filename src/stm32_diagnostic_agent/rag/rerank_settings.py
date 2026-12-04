"""独立的 Rerank 凭据和检索结果控制配置。"""

import os
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from dotenv import dotenv_values
from pydantic import BaseModel, ConfigDict, Field, HttpUrl, SecretStr, ValidationError, model_validator

from stm32_diagnostic_agent.exceptions import ConfigurationError


class ResultControls(BaseModel):
    """限制候选和输出数量，预算以正文 Unicode 字符数计。"""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True)
    enabled: bool = False
    candidate_k: int = Field(default=20, ge=1, le=1000)
    top_k: int = Field(default=5, gt=0)
    score_threshold: float | None = Field(default=None, ge=0, le=1, allow_inf_nan=False)
    deduplicate: bool = True
    max_chars: int = Field(default=4000, gt=0)
    on_error: Literal["raise", "rrf"] = "raise"

    @model_validator(mode="after")
    def check_limits(self) -> "ResultControls":
        """限制最终输出数量不超过候选数量。"""
        if self.top_k > self.candidate_k:
            raise ValueError("最终 Top K 不能超过候选数量")
        return self


class CohereSettings(BaseModel):
    """存放专用 Rerank API 配置，隐藏凭据及校验错误的原始输入。"""

    model_config = ConfigDict(frozen=True, hide_input_in_errors=True, str_strip_whitespace=True)
    api_key: SecretStr = Field(repr=False)
    base_url: HttpUrl = Field(default="https://api.cohere.com", validate_default=True)
    model: str = Field(default="rerank-v3.5", min_length=1)
    timeout: float = Field(default=30, gt=0, allow_inf_nan=False)

    @model_validator(mode="after")
    def check_endpoint(self) -> "CohereSettings":
        """要求非空密钥和 HTTPS 基地址，凭据只能通过认证头传递。"""
        key = self.api_key.get_secret_value()
        if not key or any(char.isspace() for char in key):
            raise ValueError("RERANK_API_KEY 必须非空且不含空白")
        url = self.base_url
        if (url.scheme != "https" or url.username is not None or url.password is not None
                or url.query is not None or url.fragment is not None or (url.path or "").rstrip("/").endswith("/rerank")):
            raise ValueError("RERANK_BASE_URL 必须是无凭据、查询及片段的 HTTPS 基地址")
        return self


class SiliconFlowSettings(CohereSettings):
    """硅基流动文本重排配置，使用同一套凭据及超时校验。"""

    base_url: HttpUrl = Field(default="https://api.siliconflow.cn", validate_default=True)
    model: str = Field(default="BAAI/bge-reranker-v2-m3", min_length=1)

    @model_validator(mode="after")
    def check_base_path(self) -> "SiliconFlowSettings":
        """接受官方根地址，避免重复拼接版本路径。"""
        if (self.base_url.path or "").strip("/"):
            raise ValueError("硅基流动 RERANK_BASE_URL 请填写根地址")
        return self


def load_rerank_settings(
    env_file: str | Path | None = ".env", *, enabled: bool | None = None,
) -> tuple[ResultControls, CohereSettings | None]:
    """读取独立 RERANK_*，进程环境覆盖文件，显式 enabled 覆盖两者。"""
    try:
        values = {}
        if env_file is not None and Path(env_file).exists():
            with Path(env_file).open(encoding="utf-8") as stream:
                values.update(dotenv_values(stream=stream, interpolate=False))
    except (OSError, UnicodeError):
        raise ConfigurationError("无法读取 Rerank 配置文件") from None
    values.update(os.environ)
    controls = {
        field: values[f"RERANK_{field.upper()}"]
        for field in ResultControls.model_fields if f"RERANK_{field.upper()}" in values
    }
    if controls.get("score_threshold") == "":
        del controls["score_threshold"]
    if enabled is not None:
        controls["enabled"] = enabled
    try:
        options = ResultControls.model_validate(controls)
        if not options.enabled:
            return options, None
        provider = {
            field: values[f"RERANK_{field.upper()}"]
            for field in CohereSettings.model_fields if f"RERANK_{field.upper()}" in values
        }
        try:
            host = urlsplit(provider.get("base_url") or "").hostname
        except ValueError:
            host = None  # 交给模型校验并输出安全错误。
        schema = SiliconFlowSettings if host == "api.siliconflow.cn" else CohereSettings
        return options, schema.model_validate(provider)
    except ValidationError as error:
        fields = {str(item["loc"][0]).upper() for item in error.errors(include_input=False) if item["loc"]}
        message = "、".join(f"RERANK_{field}" for field in sorted(fields))
        raise ConfigurationError(f"Rerank 配置无效：{message or '请检查密钥、基地址和数量上限'}") from None
