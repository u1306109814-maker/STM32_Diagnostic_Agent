"""Embedding 独立配置、真实 SDK 内存协议、错误分类和响应边界的离线测试。"""

import json
import traceback
import uuid
from unittest.mock import Mock

import httpx
import pytest
from langchain_openai import OpenAIEmbeddings
from openai import APIConnectionError, APIStatusError, APITimeoutError

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag import embeddings as embedding_module
from stm32_diagnostic_agent.rag.embeddings import EmbeddingClient, EmbeddingError, validate_vectors
from stm32_diagnostic_agent.rag.settings import EmbeddingSettings, load_rag_settings


@pytest.fixture(autouse=True)
def clear_embedding_environment(monkeypatch):
    """清理本模块使用的环境变量，确保不读取用户真实设置；无返回值。"""
    for name in ("EMBEDDING_API_KEY", "EMBEDDING_BASE_URL", "EMBEDDING_MODEL", "EMBEDDING_TIMEOUT",
                 "EMBEDDING_BATCH_SIZE", "EMBEDDING_DIMENSION", "CHROMA_PERSIST_DIRECTORY", "CHROMA_COLLECTION"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def embedding_settings():
    """返回随机测试凭据的独立配置，不代表真实服务。"""
    return EmbeddingSettings(api_key=f"test-only-{uuid.uuid4().hex}", base_url="https://mock.invalid/v1", model="mock-embedding")


def test_independent_environment_file_and_precedence(tmp_path, monkeypatch, embedding_settings):
    """验证文件加载、进程优先、独立凭据、维度及存储配置，且不暴露测试秘密。"""
    secret = embedding_settings.api_key.get_secret_value()
    env_file = tmp_path / ".env"
    env_file.write_text(
        f"EMBEDDING_API_KEY={secret}\nEMBEDDING_BASE_URL=https://mock.invalid/v1\nEMBEDDING_MODEL=file-model\n"
        "EMBEDDING_TIMEOUT=8.5\nEMBEDDING_BATCH_SIZE=2\nEMBEDDING_DIMENSION=4\nCHROMA_COLLECTION=test_collection\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("EMBEDDING_MODEL", "environment-model")
    monkeypatch.setenv("LLM_API_KEY", "different-test-value")
    config, storage = load_rag_settings(env_file)
    assert config.api_key.get_secret_value() == secret
    assert config.model == "environment-model"
    assert config.timeout == 8.5 and config.batch_size == 2 and config.dimension == 4
    assert storage.collection_name == "test_collection"
    assert secret not in repr(config)
    assert secret not in json.dumps(config.identity())


def test_no_llm_credential_fallback(monkeypatch):
    """仅存在聊天凭据时仍报告 Embedding 配置缺失。"""
    monkeypatch.setenv("LLM_API_KEY", "test-only")
    monkeypatch.setenv("OPENAI_API_KEY", "test-only")
    with pytest.raises(ConfigurationError, match="EMBEDDING_API_KEY"):
        load_rag_settings(None)


@pytest.mark.parametrize(("variable", "value"), [
    ("EMBEDDING_API_KEY", ""), ("EMBEDDING_MODEL", " "), ("EMBEDDING_BASE_URL", "ftp://mock.invalid"),
    ("EMBEDDING_BASE_URL", "https://user:password@mock.invalid/v1"),
    ("EMBEDDING_TIMEOUT", "nan"), ("EMBEDDING_TIMEOUT", "0"),
    ("EMBEDDING_BATCH_SIZE", "0"), ("EMBEDDING_DIMENSION", "-1"),
    ("CHROMA_COLLECTION", "invalid/name"), ("CHROMA_PERSIST_DIRECTORY", ""),
])
def test_invalid_environment_is_safe(monkeypatch, embedding_settings, variable, value):
    """验证无效输入仅输出变量名，公开异常不包含凭据。"""
    secret = embedding_settings.api_key.get_secret_value()
    monkeypatch.setenv("EMBEDDING_API_KEY", secret)
    monkeypatch.setenv("EMBEDDING_MODEL", "mock-model")
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://mock.invalid/v1")
    monkeypatch.setenv(variable, value)
    with pytest.raises(ConfigurationError) as caught:
        load_rag_settings(None)
    assert variable in str(caught.value)
    assert secret not in "".join(traceback.format_exception(caught.value))


def test_optional_dimension_and_file_failure(tmp_path, monkeypatch, embedding_settings):
    """空维度采用自动发现，文件路径不可读时明确报错。"""
    monkeypatch.setenv("EMBEDDING_API_KEY", embedding_settings.api_key.get_secret_value())
    monkeypatch.setenv("EMBEDDING_BASE_URL", "https://mock.invalid/v1")
    monkeypatch.setenv("EMBEDDING_MODEL", "mock-model")
    monkeypatch.setenv("EMBEDDING_DIMENSION", "")
    config, storage = load_rag_settings(tmp_path / "missing.env")
    assert config.dimension is None and config.timeout == 60
    assert storage.persist_directory.as_posix() == "data/chroma_db"
    with pytest.raises(ConfigurationError, match="无法读取"):
        load_rag_settings(tmp_path)


def test_constructor_and_empty_input(monkeypatch, embedding_settings):
    """验证独立配置传入 SDK，关闭重试与分词器处理，空列表不请求服务。"""
    constructor = Mock()
    monkeypatch.setattr(embedding_module, "OpenAIEmbeddings", constructor)
    client = EmbeddingClient(embedding_settings)
    assert client.embed_documents([]) == []
    constructor.return_value.embed_documents.assert_not_called()
    options = constructor.call_args.kwargs
    assert options["api_key"] == embedding_settings.api_key
    assert options["request_timeout"] == 60
    assert options["max_retries"] == 0 and options["check_embedding_ctx_length"] is False
    with pytest.raises(ValueError):
        client.embed_documents([""])


def test_sdk_batch_protocol_with_mock_transport(monkeypatch, embedding_settings):
    """使用真实 OpenAIEmbeddings/SDK 和内存 HTTP，验证批次、认证、超时及浮点响应。"""
    settings = embedding_settings.model_copy(update={"batch_size": 1, "timeout": 7.5})
    requests = []

    def respond(request):
        """校验请求并返回固定四维向量；不访问网络。"""
        body = json.loads(request.content)
        requests.append(body)
        assert request.url.path == "/v1/embeddings"
        assert request.headers["authorization"] == f"Bearer {settings.api_key.get_secret_value()}"
        assert body["model"] == settings.model and body["encoding_format"] == "float"
        assert request.extensions["timeout"]["read"] == 7.5
        return httpx.Response(200, json={"object": "list", "model": settings.model,
            "data": [{"object": "embedding", "index": 0, "embedding": [1.0, 2.0, 3.0, 4.0]}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1}})

    with httpx.Client(transport=httpx.MockTransport(respond)) as http_client:
        model = OpenAIEmbeddings(
            api_key=settings.api_key, base_url=str(settings.base_url), model=settings.model,
            request_timeout=settings.timeout, chunk_size=1, max_retries=0, check_embedding_ctx_length=False,
            model_kwargs={"encoding_format": "float"}, http_client=http_client,
        )
        monkeypatch.setattr(embedding_module, "OpenAIEmbeddings", Mock(return_value=model))
        assert EmbeddingClient(settings).embed_documents(["模拟 A", "模拟 B"]) == [[1, 2, 3, 4], [1, 2, 3, 4]]
    assert [request["input"] for request in requests] == [["模拟 A"], ["模拟 B"]]


def test_embedding_filters_sensitive_text_before_sdk(monkeypatch, embedding_settings):
    model = Mock()
    model.embed_documents.return_value = [[1.0, 2.0, 3.0, 4.0]]
    monkeypatch.setattr(embedding_module, "OpenAIEmbeddings", Mock(return_value=model))
    original = "电压诊断 api_key=sk-test-only-1234567890 手机号13800138000"
    assert EmbeddingClient(embedding_settings).embed_query(original) == [1, 2, 3, 4]
    sent = model.embed_documents.call_args.args[0][0]
    assert "sk-test-only-1234567890" not in sent and "13800138000" not in sent
    assert "电压诊断" in sent


@pytest.mark.parametrize(("kind", "expected"), [("timeout", "timeout"), ("connection", "connection"), (401, "authentication"), (429, "rate_limit"), (500, "api_status"), ("unknown", "unexpected"), ("init", "client_init")])
def test_embedding_errors_do_not_leak(monkeypatch, embedding_settings, caplog, kind, expected):
    """注入包含测试秘密的错误，验证错误分类、日志及公开 traceback 不泄露。"""
    secret = embedding_settings.api_key.get_secret_value()
    request = httpx.Request("POST", "https://mock.invalid/v1/embeddings")
    model = Mock()
    if kind == "init":
        monkeypatch.setattr(embedding_module, "OpenAIEmbeddings", Mock(side_effect=ValueError(secret)))
    else:
        error = {"timeout": APITimeoutError(request=request), "connection": APIConnectionError(message=secret, request=request)}.get(kind)
        if isinstance(kind, int):
            error = APIStatusError(secret, response=httpx.Response(kind, request=request), body={"error": secret})
        model.embed_documents.side_effect = error or ValueError(secret)
        monkeypatch.setattr(embedding_module, "OpenAIEmbeddings", Mock(return_value=model))
    with pytest.raises(EmbeddingError) as caught:
        EmbeddingClient(embedding_settings).embed_documents(["模拟输入"])
    assert caught.value.code == expected
    assert secret not in caplog.text
    assert secret not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("vectors", [[], [[1], [1]], [[]], [None], [[1, 2], [1]], [[float("nan")]], [[True]], [["bad"]]])
def test_invalid_embedding_responses(vectors):
    """验证数量、形状和非有限值异常不会流入数据库。"""
    with pytest.raises(EmbeddingError):
        validate_vectors(vectors, 1)


def test_configured_dimension_mismatch():
    """验证显式期望维度与返回维度冲突时拒绝输出。"""
    with pytest.raises(EmbeddingError) as caught:
        validate_vectors([[1, 2]], 1, 3)
    assert caught.value.code == "dimension"
