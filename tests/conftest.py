"""离线测试公共配置；清理 LLM 环境并阻断真实网络连接，不读取本地密钥。"""

import socket
import uuid

import pytest

from stm32_diagnostic_agent.config import LLMSettings


@pytest.fixture(autouse=True)
def offline_environment(monkeypatch):
    """每例清理四个配置变量、禁用追踪并阻断 socket 连接；无返回值。"""
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL", "LLM_TIMEOUT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("LANGSMITH_TRACING", "false")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "false")

    def block_network(*args, **kwargs):
        """拒绝任何真实 socket 连接；参数仅为兼容被替换的方法。"""
        raise AssertionError("离线测试禁止访问真实网络")

    monkeypatch.setattr(socket.socket, "connect", block_network)
    monkeypatch.setattr(socket.socket, "connect_ex", block_network)


@pytest.fixture
def settings():
    """返回带随机测试标记的配置；标记不是真实 API Key，不访问文件。"""
    return LLMSettings(
        api_key=f"test-only-{uuid.uuid4().hex}",
        base_url="https://mock.invalid/v1",
        model="mock-chat",
        timeout=12.5,
    )
