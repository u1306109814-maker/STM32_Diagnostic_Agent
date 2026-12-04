"""验证环境变量加载、Pydantic 校验及错误脱敏；所有配置均在测试内构造。"""

import os
import traceback

import pytest
from pydantic import ValidationError

from stm32_diagnostic_agent.config import LLMSettings, load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError


def test_environment_overrides_file(tmp_path, monkeypatch, settings):
    """验证进程变量覆盖文件且加载不会修改环境；输入为临时文件及测试配置。"""
    env_file = tmp_path / ".env"
    secret = settings.api_key.get_secret_value()
    env_file.write_text(
        f"LLM_API_KEY={secret}\nLLM_BASE_URL=https://file.invalid/v1\n"
        "LLM_MODEL=file-model\nLLM_TIMEOUT=5\n", encoding="utf-8",
    )
    monkeypatch.setenv("LLM_MODEL", " environment-model ")
    monkeypatch.setenv("LLM_TIMEOUT", "7.5")
    loaded = load_settings(env_file)
    assert loaded.model == "environment-model"
    assert loaded.timeout == 7.5
    assert loaded.api_key.get_secret_value() == secret
    assert str(loaded.base_url) == "https://file.invalid/v1"
    assert "LLM_API_KEY" not in os.environ
    assert secret not in repr(loaded)


def test_environment_only_and_missing_file(tmp_path, monkeypatch, settings):
    """验证无文件时可仅读取环境变量，并使用默认 30 秒超时。"""
    monkeypatch.setenv("LLM_API_KEY", settings.api_key.get_secret_value())
    monkeypatch.setenv("LLM_BASE_URL", str(settings.base_url))
    monkeypatch.setenv("LLM_MODEL", settings.model)
    assert load_settings(None).timeout == 30
    assert load_settings(tmp_path / "missing.env").model == settings.model


def test_empty_environment_does_not_fall_back(tmp_path, monkeypatch, settings):
    """验证空进程变量不回退到文件密钥，错误仅指出变量名。"""
    env_file = tmp_path / ".env"
    env_file.write_text(f"LLM_API_KEY={settings.api_key.get_secret_value()}\n", encoding="utf-8")
    monkeypatch.setenv("LLM_API_KEY", "")
    with pytest.raises(ConfigurationError) as caught:
        load_settings(env_file)
    assert "LLM_API_KEY" in str(caught.value)
    assert settings.api_key.get_secret_value() not in str(caught.value)


@pytest.mark.parametrize(("field", "value"), [
    ("api_key", ""), ("api_key", "   "), ("api_key", " test-only "),
    ("model", ""), ("model", " \t"),
    ("base_url", "not-a-url"), ("base_url", "ftp://mock.invalid"),
    ("base_url", "https://user:password@mock.invalid/v1"),
    ("base_url", "https://mock.invalid/v1?key=test-only"),
    ("base_url", "https://mock.invalid/v1#fragment"),
    ("timeout", "bad-number"), ("timeout", 0), ("timeout", -1),
    ("timeout", "nan"), ("timeout", "inf"),
])
def test_invalid_configuration(field, value, settings):
    """对外部配置逐项注入非法值，验证 Pydantic 拒绝输入且异常文本不回显。"""
    values = settings.model_dump()
    values[field] = value
    with pytest.raises(ValidationError) as caught:
        LLMSettings.model_validate(values)
    assert "input_value" not in str(caught.value)


def test_configuration_errors_do_not_expose_values(monkeypatch, settings):
    """将测试秘密置于非法配置值中，验证公开异常及 traceback 不含输入。"""
    secret = settings.api_key.get_secret_value()
    monkeypatch.setenv("LLM_API_KEY", secret)
    monkeypatch.setenv("LLM_BASE_URL", f"https://mock.invalid/?key={secret}")
    monkeypatch.setenv("LLM_MODEL", settings.model)
    monkeypatch.setenv("LLM_TIMEOUT", secret)
    with pytest.raises(ConfigurationError) as caught:
        load_settings(None)
    rendered = "".join(traceback.format_exception(caught.value))
    assert secret not in rendered
    assert "LLM_BASE_URL" in str(caught.value)
    assert "LLM_TIMEOUT" in str(caught.value)


def test_missing_required_configuration():
    """验证三个必填变量缺失时一次报告变量名，不要求设置超时。"""
    with pytest.raises(ConfigurationError) as caught:
        load_settings(None)
    for name in ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL"):
        assert name in str(caught.value)
    assert "LLM_TIMEOUT" not in str(caught.value)


def test_env_file_read_failure(tmp_path):
    """将配置路径指向目录，验证读取失败被明确报告，不静默忽略。"""
    with pytest.raises(ConfigurationError, match="无法读取"):
        load_settings(tmp_path)


def test_env_secret_is_not_interpolated(tmp_path, monkeypatch, settings):
    """验证文件中的美元插值表达式保留原样，不改变密钥内容。"""
    monkeypatch.setenv("TEST_EXPANSION", "changed")
    secret = settings.api_key.get_secret_value() + "${TEST_EXPANSION}"
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"LLM_API_KEY='{secret}'\nLLM_BASE_URL=https://mock.invalid/v1\nLLM_MODEL=mock-chat\n",
        encoding="utf-8",
    )
    assert load_settings(env_file).api_key.get_secret_value() == secret
