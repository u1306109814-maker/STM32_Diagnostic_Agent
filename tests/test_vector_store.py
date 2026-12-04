"""使用确定性 Embeddings 与真实本地 Chroma 验证持久化和索引同步；不访问模型 API。"""

import hashlib
import json
import subprocess
import sys
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from stm32_diagnostic_agent.rag import ChunkingConfig, DocumentChunker, KnowledgeLoader
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingProfile, EmbeddingSettings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


class DeterministicEmbeddings(Embeddings):
    """正文 SHA-256 决定向量，记录实际向量化文本，用于核对成本与复用。"""

    def __init__(self, dimension=8):
        """设定模拟向量维度，初始化调用记录；不加载任何模型。"""
        self.dimension = dimension
        self.calls = []

    def embed_documents(self, texts):
        """为输入列表返回固定维度向量，并记录一次批量调用。"""
        self.calls.append(list(texts))
        return [[hashlib.sha256(text.encode()).digest()[index % 32] / 255 for index in range(self.dimension)] for text in texts]

    def embed_query(self, text):
        """满足 Embeddings 抽象接口，测试中不执行数据库查询。"""
        return self.embed_documents([text])[0]


@pytest.fixture
def store_parts(tmp_path):
    """为每项测试提供独立的临时数据库配置、模型身份与确定性向量器。"""
    settings = ChromaSettings(persist_directory=tmp_path / "database", collection_name="test_knowledge")
    profile = EmbeddingProfile(base_url="https://mock.invalid/v1", model="deterministic-v1")
    return settings, DeterministicEmbeddings(), profile


def chunks_for(root, text, source="manual.md"):
    """使用第 4.1 步真实加载/切分生成块，不在本步重复实现这些规则。"""
    path = root / source
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return DocumentChunker(ChunkingConfig(chunk_size=100, chunk_overlap=10)).split_documents(KnowledgeLoader(root).load_file(source))


def test_create_persist_reload_and_lossless_metadata(tmp_path, store_parts):
    """验证块 ID、向量、正文、未知值与列表 Metadata 完整保存，并可无 API 重新加载。"""
    settings, fake, profile = store_parts
    chunks = chunks_for(tmp_path / "knowledge", "# 模拟资料\n内容。\n\n## 子章节\n其他内容。")
    index = ChromaIndex(settings, fake, profile)
    result = index.sync_documents(chunks)
    assert result["count"] == len(chunks) and result["dimension"] == 8
    assert len(fake.calls) == 1
    restored = ChromaIndex(settings, fake, profile)
    assert restored.count() == len(chunks)
    assert len(fake.calls) == 1
    by_id = {chunk.id: chunk for chunk in restored.get_documents()}
    for original in chunks:
        assert by_id[original.id].page_content == original.page_content
        assert by_id[original.id].metadata == original.metadata
        assert by_id[original.id].metadata["chip_model"] is None
    records = restored._store.get(include=["documents", "metadatas", "embeddings"])
    assert all(len(vector) == 8 for vector in records["embeddings"])
    assert settings.persist_directory.joinpath("chroma.sqlite3").is_file()


def test_persistence_in_fresh_process(tmp_path, store_parts):
    """以独立 Python 进程直接重开 Chroma 文件，排除仅依赖当前进程缓存的假持久化。"""
    settings, fake, profile = store_parts
    chunks = chunks_for(tmp_path / "knowledge", "# 模拟资料\n内容。")
    ChromaIndex(settings, fake, profile).sync_documents(chunks)
    code = (
        "import json,sys,chromadb; from chromadb.config import Settings; "
        "client=chromadb.PersistentClient(path=sys.argv[1],settings=Settings(anonymized_telemetry=False)); "
        "c=client.get_collection(sys.argv[2],embedding_function=None); "
        "print(json.dumps({'count':c.count(),'config':json.loads(c.metadata['index_config'])}))"
    )
    completed = subprocess.run(
        [sys.executable, "-c", code, str(settings.persist_directory), settings.collection_name],
        capture_output=True, text=True, timeout=60, check=True,
    )
    persisted = json.loads(completed.stdout.strip().splitlines()[-1])
    assert persisted["count"] == len(chunks)
    assert persisted["config"]["dimension"] == 8


def test_repeated_build_skips_embeddings_and_duplicates(tmp_path, store_parts):
    """相同快照及批内重复 ID 均幂等，重开数据库后也不再次向量化。"""
    settings, fake, profile = store_parts
    chunks = chunks_for(tmp_path / "knowledge", "# 模拟资料\n不变内容。")
    index = ChromaIndex(settings, fake, profile)
    index.sync_documents(chunks)
    second = index.sync_documents(chunks + chunks)
    assert second["unchanged"] == len(chunks)
    assert second["embedded_texts"] == 0 and second["added"] == 0
    reloaded = ChromaIndex(settings, fake, profile)
    assert reloaded.sync_documents(chunks)["embedded_texts"] == 0
    assert len(fake.calls) == 1 and reloaded.count() == len(chunks)


def test_changed_document_removes_stale_ids_and_reuses_unchanged_text(tmp_path, store_parts):
    """文件摘要改变使 ID 全部变化时，未变化章节复用旧向量，旧版本 ID 无残留。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    first = chunks_for(root, "# 保持不变\n模拟内容 A。\n\n# 修改章节\n模拟旧内容。")
    index = ChromaIndex(settings, fake, profile)
    index.sync_documents(first)
    second = chunks_for(root, "# 保持不变\n模拟内容 A。\n\n# 修改章节\n模拟新内容。")
    result = index.sync_documents(second)
    assert result["deleted"] == len(first)
    assert result["embedded_texts"] == 1 and result["reused_vectors"] == 1
    assert set(chunk.id for chunk in index.get_documents()) == set(chunk.id for chunk in second)
    assert {chunk.id for chunk in first}.isdisjoint(chunk.id for chunk in second)


def test_upsert_metadata_update_and_identical_text_reuse(tmp_path, store_parts):
    """验证按 ID 更新 Metadata 不重新向量化，其他来源相同正文也可复用向量。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    first = chunks_for(root, "相同模拟正文", "a.txt")
    second = chunks_for(root, "相同模拟正文", "b.txt")
    index = ChromaIndex(settings, fake, profile)
    index.upsert_documents(first)
    added = index.upsert_documents(second)
    assert added["reused_vectors"] == 1 and added["embedded_texts"] == 0
    updated = first[0].model_copy(deep=True)
    updated.metadata["review"] = {"status": None, "tags": ["mock", "verified-format"]}
    result = index.upsert_documents([updated])
    assert result["updated"] == 1 and result["embedded_texts"] == 0
    assert len(fake.calls) == 1
    assert any(chunk.metadata.get("review") == updated.metadata["review"] for chunk in index.get_documents())


def test_source_sync_full_sync_and_delete(tmp_path, store_parts):
    """验证限定来源替换不影响其他文件，全量快照清理已移除来源，支持幂等删除。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    first = chunks_for(root, "模拟 A", "a.txt")
    second = chunks_for(root, "模拟 B", "b.txt")
    index = ChromaIndex(settings, fake, profile)
    index.sync_documents(first + second)
    index.sync_documents([], sources=["a.txt"])
    assert [chunk.metadata["source"] for chunk in index.get_documents()] == ["b.txt"]
    index.upsert_documents(first)
    assert index.sync_documents(first)["deleted"] == len(second)
    assert index.delete_documents(["missing"]) == 0
    assert index.delete_source("a.txt") == len(first)
    assert index.delete_source("a.txt") == 0 and index.count() == 0
    assert index.info()["dimension"] == 8


@pytest.mark.parametrize("change", ["model", "base_url", "dimension"])
def test_incompatible_index_rejected_before_embedding(tmp_path, store_parts, change):
    """模型、端点或显式维度改变均拒绝重新加载，不触发 API 或修改旧数据。"""
    settings, fake, profile = store_parts
    chunks = chunks_for(tmp_path / "knowledge", "模拟资料")
    index = ChromaIndex(settings, fake, profile)
    index.sync_documents(chunks)
    changed = EmbeddingProfile(
        model="different" if change == "model" else profile.model,
        base_url="https://another.invalid/v1" if change == "base_url" else profile.base_url,
    )
    with pytest.raises(VectorStoreError) as caught:
        ChromaIndex(settings, fake, changed, expected_dimension=9 if change == "dimension" else None)
    assert caught.value.code == "incompatible"
    assert len(fake.calls) == 1 and index.count() == len(chunks)


def test_dimension_drift_rejected_without_deleting_old_data(tmp_path, store_parts):
    """供应商在相同模型名下返回不同维度时，写前拒绝且保留旧块。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    index = ChromaIndex(settings, fake, profile)
    old = chunks_for(root, "旧的模拟资料")
    index.sync_documents(old)
    fake.dimension = 9
    with pytest.raises(EmbeddingError, match="维度"):
        index.sync_documents(chunks_for(root, "新的模拟资料"))
    assert [chunk.id for chunk in index.get_documents()] == [chunk.id for chunk in old]


def test_embedding_failure_preserves_old_records(tmp_path, store_parts, monkeypatch):
    """Embedding 出错时不进行数据库写入或提前删除旧块。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    index = ChromaIndex(settings, fake, profile)
    old = chunks_for(root, "旧资料")
    index.sync_documents(old)
    monkeypatch.setattr(fake, "embed_documents", Mock(side_effect=EmbeddingError("模拟超时", code="timeout")))
    with pytest.raises(EmbeddingError):
        index.sync_documents(chunks_for(root, "新资料"))
    assert {chunk.id for chunk in index.get_documents()} == {chunk.id for chunk in old}


def test_storage_failure_retains_old_data_and_retry_converges(tmp_path, store_parts, monkeypatch):
    """注入 upsert 失败，验证未提前删除旧块；恢复存储后同快照重试可完成。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    index = ChromaIndex(settings, fake, profile)
    old = chunks_for(root, "旧资料")
    new = chunks_for(root, "新资料")
    index.sync_documents(old)
    with monkeypatch.context() as patch:
        patch.setattr(index._collection, "upsert", Mock(side_effect=RuntimeError("private-error-detail")))
        with pytest.raises(VectorStoreError) as caught:
            index.sync_documents(new)
        assert "private-error-detail" not in str(caught.value)
    assert {chunk.id for chunk in index.get_documents()} == {chunk.id for chunk in old}
    index.sync_documents(new)
    assert {chunk.id for chunk in index.get_documents()} == {chunk.id for chunk in new}


def test_invalid_input_before_embedding(tmp_path, store_parts):
    """缺少 ID、冲突 ID、不支持的 Metadata 和错误同步范围均在调用 API 前拒绝。"""
    settings, fake, profile = store_parts
    index = ChromaIndex(settings, fake, profile)
    original = chunks_for(tmp_path / "knowledge", "模拟资料")[0]
    changed = original.model_copy(update={"page_content": "冲突内容"}, deep=True)
    invalid_metadata = original.model_copy(deep=True)
    invalid_metadata.metadata["bad"] = float("nan")
    for documents in ([Document(page_content="no id", metadata={"source": "a.txt"})], [original, changed], [invalid_metadata]):
        with pytest.raises(VectorStoreError) as caught:
            index.upsert_documents(documents)
        assert caught.value.code == "invalid_input"
    with pytest.raises(VectorStoreError):
        index.sync_documents([original], sources=["other.txt"])
    with pytest.raises(VectorStoreError):
        index.sync_documents([], sources="a.txt")
    assert not fake.calls and index.count() == 0


def test_collection_isolation_and_no_credentials_in_config(tmp_path, store_parts):
    """不同 Collection 隔离，持久化配置只保存模型身份，不保存 API Key。"""
    settings, fake, profile = store_parts
    config_with_secret = EmbeddingSettings(base_url=profile.base_url, model=profile.model, api_key="test-only-secret")
    first = ChromaIndex(settings, fake, config_with_secret)
    first.sync_documents(chunks_for(tmp_path / "knowledge", "模拟资料"))
    second_settings = settings.model_copy(update={"collection_name": "other_knowledge"})
    second = ChromaIndex(second_settings, fake, profile)
    assert second.count() == 0 and first.count() == 1
    assert "test-only-secret" not in json.dumps(first._collection.metadata)


def test_missing_index_config_and_storage_open_error(tmp_path, store_parts, monkeypatch):
    """拒绝混用无索引身份的 Collection，并安全报告本地打开错误。"""
    settings, fake, profile = store_parts
    index = ChromaIndex(settings, fake, profile)
    index._collection.modify(metadata={"unmanaged": "collection"})
    with pytest.raises(VectorStoreError, match="缺少索引配置"):
        ChromaIndex(settings, fake, profile)
    from stm32_diagnostic_agent.rag import vector_store
    monkeypatch.setattr(vector_store.chromadb, "PersistentClient", Mock(side_effect=OSError("private-error")))
    with pytest.raises(VectorStoreError) as caught:
        ChromaIndex(settings, fake, profile)
    assert "private-error" not in str(caught.value)


def test_actual_vector_dimension_is_checked_on_reload(tmp_path, store_parts):
    """持久化配置被改为错误维度时，打开索引需核对实际向量而不只信任配置。"""
    settings, fake, profile = store_parts
    index = ChromaIndex(settings, fake, profile)
    index.sync_documents(chunks_for(tmp_path / "knowledge", "模拟资料"))
    saved = json.loads(index._collection.metadata["index_config"])
    saved["dimension"] = 9
    index._collection.modify(metadata={"index_config": json.dumps(saved)})
    with pytest.raises(VectorStoreError, match="维度记录不一致"):
        ChromaIndex(settings, fake, profile)


def test_partial_batch_failure_and_idempotent_repair(tmp_path, store_parts, monkeypatch):
    """真实写入首批后注入第二批失败，旧块保留；重试复用已保存新向量并清理残留。"""
    settings, fake, profile = store_parts
    root = tmp_path / "knowledge"
    index = ChromaIndex(settings, fake, profile)
    old = chunks_for(root, "# 旧章节\n模拟旧内容。")
    index.sync_documents(old)
    new = chunks_for(root, "\n".join(f"# 模拟章节 {number}\n独立内容 {number}。\n" for number in range(300)))
    upsert = index._collection.upsert
    calls = 0

    def fail_second_batch(**kwargs):
        """只在第二次真实 upsert 前注入故障，保留第一批实际写入结果。"""
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated disk failure")
        return upsert(**kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(index._collection, "upsert", fail_second_batch)
        with pytest.raises(VectorStoreError):
            index.sync_documents(new)
    partial_count = index.count()
    assert 1 < partial_count < len(new) + 1
    assert old[0].id in {chunk.id for chunk in index.get_documents()}
    result = index.sync_documents(new)
    assert result["embedded_texts"] == len(new) - (partial_count - 1)
    assert result["deleted"] == 1
    assert {chunk.id for chunk in index.get_documents()} == {chunk.id for chunk in new}
