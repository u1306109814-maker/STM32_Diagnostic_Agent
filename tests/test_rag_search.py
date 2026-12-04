"""使用确定性向量和临时 Chroma 验证检索、旧库过滤和故障处理。"""

import json
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from stm32_diagnostic_agent.rag import search
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.retrieval import VectorRetriever
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError


class FixedEmbeddings(Embeddings):
    """用文本数字构造一维向量，分别记录建库和查询调用。"""

    def __init__(self):
        """初始化调用记录。"""
        self.query_calls = []
        self.document_calls = []

    def embed_documents(self, texts):
        """将数字文本转成确定性文档向量。"""
        self.document_calls.append(texts)
        return [[float(text)] for text in texts]

    def embed_query(self, text):
        """记录查询，只返回固定查询向量。"""
        self.query_calls.append(text)
        return [0.0]


@pytest.fixture
def database(tmp_path):
    """提供尚未创建的临时库配置、向量器和模拟服务身份。"""
    storage = ChromaSettings(persist_directory=tmp_path / "search-index")
    settings = EmbeddingSettings(
        api_key="test-only", base_url="https://mock.invalid/v1", model="test-search",
    )
    return storage, FixedEmbeddings(), settings


@pytest.fixture
def populated(database):
    """使用第 4.2 步接口写入六条记录，按已有结构重新打开。"""
    storage, embeddings, profile = database
    index = ChromaIndex(storage, embeddings, profile)
    index.upsert_documents([
        Document(
            id=f"chunk-{number}", page_content=str(number),
            metadata={
                "source": "one.md" if number in (1, 2, 5) else "two.txt",
                "file_type": "markdown" if number in (1, 2, 5) else "txt",
                "chip_model": ("STM32G0" if number in (2, 3, 5) else None),
                "section_path": ["模拟资料"],
            },
        )
        for number in (6, 3, 1, 5, 2, 4)
    ])
    return ChromaIndex(storage, embeddings, profile, create_if_missing=False)


def test_native_distances_top_k_and_query_only(populated):
    """确认默认 K=5，平方 L2 原值升序，并且查询阶段只调用查询向量接口。"""
    retriever = VectorRetriever(populated)
    hits = retriever.search(" 示例 ")
    assert [hit.score for hit in hits] == [1, 4, 9, 16, 25]
    assert hits[0].chunk_id == "chunk-1" and hits[0].text == "1"
    assert hits[0].score_type == "squared_l2_distance"
    assert hits[0].metadata["chip_model"] is None
    assert hits[0].metadata["section_path"] == ["模拟资料"]
    assert len(retriever.search("示例", top_k=2)) == 2
    assert len(retriever.search("示例", top_k=100)) == 6
    assert populated.embeddings.query_calls == ["示例"] * 3
    assert len(populated.embeddings.document_calls) == 1


@pytest.mark.parametrize(("threshold", "scores"), [(4, [1, 4]), (3, [1]), (0, []), (100, [1, 4])])
def test_inclusive_distance_threshold(populated, threshold, scores):
    """校验距离上限包含边界，并受 Top K 限制。"""
    assert [hit.score for hit in VectorRetriever(populated).search(
        "示例", top_k=2, score_threshold=threshold,
    )] == scores


@pytest.mark.parametrize(("conditions", "ids"), [
    ({"chip_model": "STM32G0"}, ["chunk-2", "chunk-3", "chunk-5"]),
    ({"file_type": "txt"}, ["chunk-3", "chunk-4", "chunk-6"]),
    ({"source": "one.md"}, ["chunk-1", "chunk-2", "chunk-5"]),
    ({"chip_model": "STM32G0", "file_type": "markdown", "source": "one.md"}, ["chunk-2", "chunk-5"]),
])
def test_filters_before_ranking(populated, conditions, ids):
    """较近的不匹配项不得占据 Top K，单条件和交集都适用于旧库 JSON。"""
    retriever = VectorRetriever(populated)
    assert [hit.chunk_id for hit in retriever.search("示例", metadata_filter=conditions)] == ids
    assert [hit.chunk_id for hit in retriever.search("示例", metadata_filter=conditions, top_k=1)] == ids[:1]


def test_empty_and_no_candidates_skip_embedding(database, populated):
    """空库和未命中过滤条件返回空列表，不调用模型。"""
    storage, embeddings, profile = database
    empty_storage = storage.model_copy(update={"collection_name": "empty_index"})
    empty = ChromaIndex(empty_storage, embeddings, profile)
    assert VectorRetriever(empty).search("示例") == []
    assert VectorRetriever(populated).search("示例", metadata_filter={"chip_model": "STM32F4"}) == []
    assert not embeddings.query_calls


@pytest.mark.parametrize(("query", "options"), [
    (" ", {}), (None, {}), ("Q", {"top_k": 0}), ("Q", {"top_k": True}), ("Q", {"top_k": 2.5}),
    ("Q", {"score_threshold": -1}), ("Q", {"score_threshold": float("nan")}),
    ("Q", {"score_threshold": float("inf")}), ("Q", {"score_threshold": True}),
    ("Q", {"metadata_filter": {"unknown": "x"}}), ("Q", {"metadata_filter": {"source": " "}}),
    ("Q", {"metadata_filter": {"chip_model": None}}), ("Q", {"metadata_filter": []}),
])
def test_invalid_inputs_before_database_access(query, options):
    """非法参数在读库和向量化之前报错。"""
    index = Mock()
    with pytest.raises(ValueError):
        VectorRetriever(index).search(query, **options)
    index.count.assert_not_called()


def test_embedding_failure_and_dimension_mismatch(populated, monkeypatch):
    """上游超时保留分类，查询向量维度错误在进入 Chroma 查询前拒绝。"""
    error = EmbeddingError("模拟超时", code="timeout")
    monkeypatch.setattr(populated.embeddings, "embed_query", Mock(side_effect=error))
    with pytest.raises(EmbeddingError) as caught:
        VectorRetriever(populated).search("示例")
    assert caught.value is error
    monkeypatch.setattr(populated.embeddings, "embed_query", Mock(return_value=[0.0, 1.0]))
    query = Mock()
    monkeypatch.setattr(populated._collection, "query", query)
    with pytest.raises(EmbeddingError) as caught:
        VectorRetriever(populated).search("示例")
    assert caught.value.code == "dimension"
    query.assert_not_called()


@pytest.mark.parametrize("stage", ["count", "get", "query"])
def test_storage_failures(populated, monkeypatch, stage):
    """底层读取异常以安全存储错误报告，不伪装为无命中。"""
    target = populated._store if stage == "get" else populated._collection
    monkeypatch.setattr(target, stage, Mock(side_effect=OSError("private error")))
    options = {"metadata_filter": {"file_type": "txt"}} if stage == "get" else {}
    with pytest.raises(VectorStoreError) as caught:
        VectorRetriever(populated).search("示例", **options)
    assert "private error" not in str(caught.value)


def test_missing_database_and_collection(database):
    """检索模式不会替拼错的路径或 Collection 创建空库。"""
    storage, embeddings, profile = database
    with pytest.raises(VectorStoreError) as caught:
        ChromaIndex(storage, embeddings, profile, create_if_missing=False)
    assert caught.value.code == "not_found" and not storage.persist_directory.exists()
    ChromaIndex(storage, embeddings, profile)
    other = storage.model_copy(update={"collection_name": "missing_index"})
    with pytest.raises(VectorStoreError) as caught:
        ChromaIndex(other, embeddings, profile, create_if_missing=False)
    assert caught.value.code == "not_found"


def test_cli(database, populated, monkeypatch, capsys):
    """命令行沿用已有库，显示分数、正文和来源，并报告输入失败。"""
    storage, embeddings, profile = database
    monkeypatch.setattr(search, "load_rag_settings", lambda: (profile, storage))
    monkeypatch.setattr(search, "EmbeddingClient", lambda settings: embeddings)
    assert search.main(["示例", "--top-k", "1", "--score-threshold", "4", "--chip-model", "STM32G0"]) == 0
    summary, row = capsys.readouterr().out.splitlines()
    assert summary == "命中数量：1"
    assert json.loads(row)["metadata"]["source"] == "one.md"
    assert search.main(["示例", "--top-k", "0"]) == 1
    assert "检索失败" in capsys.readouterr().out


def test_other_distance_metric_is_not_reported_as_l2(populated, monkeypatch):
    """若 Collection 使用其他距离，拒绝套用平方 L2 阈值和标签。"""
    from unittest.mock import PropertyMock

    monkeypatch.setattr(type(populated._collection), "configuration",
                        PropertyMock(return_value={"hnsw": {"space": "cosine"}}))
    with pytest.raises(VectorStoreError, match="平方 L2") as caught:
        VectorRetriever(populated).search("示例")
    assert caught.value.code == "incompatible"
