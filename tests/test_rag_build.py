"""真实验证入口的离线测试；替换 Embedding 模型，仍使用临时 Chroma 文件。"""

import hashlib
import json
from unittest.mock import Mock

import pytest
from langchain_core.embeddings import Embeddings

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag import build
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings


class BuildEmbeddings(Embeddings):
    """供入口测试使用的固定四维向量器，记录向量化次数，不调用 API。"""

    def __init__(self):
        """初始化计数器，不加载模型。"""
        self.calls = 0

    def embed_documents(self, texts):
        """把文本摘要前四字节转为浮点数，返回确定性向量。"""
        self.calls += 1
        return [[float(value) for value in hashlib.sha256(text.encode()).digest()[:4]] for text in texts]

    def embed_query(self, text):
        """满足标准 Embeddings 抽象接口，不查询数据库。"""
        return self.embed_documents([text])[0]


@pytest.fixture
def setup_build(tmp_path, monkeypatch):
    """注入独立测试配置和确定性模型，知识及数据库仅位于临时目录。"""
    embedding_settings = EmbeddingSettings(api_key="test-only", base_url="https://mock.invalid/v1", model="mock-model")
    storage = ChromaSettings(persist_directory=tmp_path / "db", collection_name="build_test")
    monkeypatch.setattr(build, "load_rag_settings", Mock(return_value=(embedding_settings, storage)))
    fake = BuildEmbeddings()
    monkeypatch.setattr(build, "EmbeddingClient", Mock(return_value=fake))
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "mock.txt").write_text("仅供测试的模拟资料", encoding="utf-8")
    return fake, knowledge, storage


def test_check_entry(setup_build, capsys):
    """验证单条连通性入口报告维度，不创建数据库。"""
    fake, knowledge, storage = setup_build
    assert build.main(["check"]) == 0
    assert "向量维度 4" in capsys.readouterr().out
    assert fake.calls == 1 and not storage.persist_directory.exists()


def test_build_entry_persists_and_repeats_without_embedding(setup_build, capsys):
    """验证完整建库入口的统计、重开和重复建库成本。"""
    fake, knowledge, storage = setup_build
    args = ["build", "--knowledge-dir", str(knowledge)]
    assert build.main(args) == 0
    first = json.loads(capsys.readouterr().out)
    assert first["chunk_count"] == first["count"] == first["reloaded_count"] == 1
    assert first["dimension"] == 4 and first["embedded_texts"] == 1
    assert build.main(args) == 0
    second = json.loads(capsys.readouterr().out)
    assert second["embedded_texts"] == 0 and second["unchanged"] == 1
    assert fake.calls == 1


@pytest.mark.parametrize("failure", [ConfigurationError("测试配置缺失"), EmbeddingError("测试超时", code="timeout")])
def test_safe_errors(setup_build, monkeypatch, capsys, failure):
    """验证配置/API 失败都以非零状态及安全错误文本结束。"""
    fake, knowledge, storage = setup_build
    if isinstance(failure, ConfigurationError):
        monkeypatch.setattr(build, "load_rag_settings", Mock(side_effect=failure))
    else:
        monkeypatch.setattr(fake, "embed_documents", Mock(side_effect=failure))
    assert build.main(["check"]) == 1
    assert "失败" in capsys.readouterr().out


def test_failed_document_load_does_not_clear_existing_collection(setup_build, capsys):
    """知识目录没有文档时拒绝建库，原有持久化记录不被当作空快照清除。"""
    fake, knowledge, storage = setup_build
    args = ["build", "--knowledge-dir", str(knowledge)]
    assert build.main(args) == 0
    capsys.readouterr()
    (knowledge / "mock.txt").unlink()
    assert build.main(args) == 1
    assert "没有支持的知识文档" in capsys.readouterr().out
    from stm32_diagnostic_agent.rag.vector_store import ChromaIndex
    settings, storage = build.load_rag_settings()
    assert ChromaIndex(storage, fake, settings).count() == 1
