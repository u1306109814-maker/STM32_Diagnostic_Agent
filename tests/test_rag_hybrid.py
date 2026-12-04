"""以临时 Chroma 和确定性查询验证 BM25+、同步及 RRF 对比入口。"""

import json
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from stm32_diagnostic_agent.rag import compare
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.hybrid import HybridRetriever, RRFConfig
from stm32_diagnostic_agent.rag.keyword import BM25Retriever, tokenize
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult, VectorRetriever
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError

FUNCTION = "HAL_UARTEx_ReceiveToIdle_DMA"


class FixedEmbeddings(Embeddings):
    """提供确定性向量并记录查询调用次数。"""

    query_count = 0

    def embed_documents(self, texts):
        """按资料中的标记生成固定文档向量。"""
        return [[1.0 if "启动" in text else 2.0] for text in texts]

    def embed_query(self, text):
        """记录单次查询，返回固定向量。"""
        self.query_count += 1
        return [0.0]


def document(chunk_id, text, chip="STM32G0", source="sample.md"):
    """构造标记明确的模拟知识库块。"""
    return Document(id=chunk_id, page_content=text, metadata={
        "chip_model": chip, "source": source, "file_type": "markdown", "section_path": ["模拟资料"],
    })


@pytest.fixture
def index(tmp_path):
    """返回已有模拟资料的临时持久化 Collection。"""
    settings = EmbeddingSettings(api_key="test-only", base_url="https://mock.invalid/v1", model="mock-bm25")
    store = ChromaIndex(ChromaSettings(persist_directory=tmp_path / "db"), FixedEmbeddings(), settings)
    store.upsert_documents([
        document("startup", "模拟资料 启动失败"),
        document("uart", f"模拟资料 串口收包 {FUNCTION} 0x0F USART_ISR ERR-104"),
        document("other", "模拟资料 HAL_UARTEx_ReceiveToIdle_DMA_ALT", chip="STM32F4", source="other.md"),
    ])
    return store


def test_tokenization_and_exact_keyword_search(index):
    """完整匹配函数、寄存器、错误码和数字，且拼写前缀不会误召回。"""
    tokens = tokenize(f"串口{FUNCTION} 0x0F USART_ISR ERR-104 115200")
    assert set(tokens) >= {"串口", FUNCTION.lower(), "0x0f", "usart_isr", "err-104", "115200"}
    retriever = BM25Retriever(index)
    assert retriever.reload() == 3
    for query in (FUNCTION.lower(), "0x0F", "USART_ISR", "ERR-104", "串口收包"):
        hits = retriever.search(query)
        assert [hit.chunk_id for hit in hits] == ["uart"]
        assert hits[0].score_type == "bm25_plus" and hits[0].score > 0
    assert retriever.search("HAL_UARTEx_ReceiveToIdle") == []
    assert retriever.search("不存在的asciiXYZ", metadata_filter={"source": "missing.md"}) == []


def test_filters_and_sync(index):
    """验证 AND、Top K、Metadata 更新、替换旧块和删除同步。"""
    retriever = BM25Retriever(index)
    conditions = {"chip_model": "STM32G0", "file_type": "markdown", "source": "sample.md"}
    assert len(retriever.search("模拟资料", metadata_filter=conditions)) == 2
    assert len(retriever.search("模拟资料", metadata_filter=conditions, top_k=1)) == 1
    assert retriever.search(FUNCTION, metadata_filter={**conditions, "chip_model": "STM32F4"}) == []
    store_doc = document("uart", f"模拟资料 串口收包 {FUNCTION} 0x0F USART_ISR ERR-104", chip="STM32H7")
    index.upsert_documents([store_doc])
    assert retriever.search(FUNCTION, metadata_filter=conditions) == []
    index.sync_documents([document("replacement", "模拟资料 ERR-999")], sources=["sample.md"])
    assert retriever.search(FUNCTION) == []
    assert [hit.chunk_id for hit in retriever.search("ERR-999")] == ["replacement"]
    assert BM25Retriever(index).search("ERR-999")[0].metadata["section_path"] == ["模拟资料"]
    index.delete_documents(["replacement", "other"])
    assert retriever.search("模拟资料") == []
    index.upsert_documents([document("symbol", "++")])
    assert retriever.search("ABC") == []


def test_rrf_ranks_weights_duplicates_and_candidate_caps():
    """以相反量级的原分数验证只使用排名，并且重复 ID 只贡献一次。"""
    vector = Mock()
    keyword = Mock()
    vector.search.return_value = [
        RetrievalResult("v", "v", 1000, {}), RetrievalResult("v", "v", 1001, {}),
        RetrievalResult("both", "both", 9999, {}),
    ]
    keyword.search.return_value = [
        RetrievalResult("both", "both", 999999, {}, "bm25_plus"),
        RetrievalResult("k", "k", 99999, {}, "bm25_plus"),
        RetrievalResult("excluded", "excluded", 10, {}, "bm25_plus"),
    ]
    config = RRFConfig(constant=1, vector_weight=1.0, keyword_weight=2.0,
                       vector_candidates=3, keyword_candidates=2)
    retriever = HybridRetriever(vector, keyword, config)
    hits = retriever.search("Q")
    assert [hit.chunk_id for hit in hits] == ["both", "k", "v"]
    assert [hit.score for hit in hits] == pytest.approx([1 / 4 + 2 / 2, 2 / 3, 1 / 2])
    assert hits[0].vector.rank == 3 and hits[0].vector.score == 9999
    assert hits[0].keyword.rank == 1 and hits[0].keyword.score_type == "bm25_plus"
    assert hits[1].vector is None and hits[1].score_type == "rrf"
    assert retriever.search("Q", mode="keyword", top_k=2) == keyword.search.return_value
    vector.search.assert_called_once_with("Q", top_k=3, metadata_filter=None)


@pytest.mark.parametrize("options", [
    {"vector_weight": -1}, {"keyword_weight": float("nan")}, {"vector_weight": float("inf")},
    {"vector_weight": 0, "keyword_weight": 0}, {"constant": -1}, {"keyword_candidates": 0},
])
def test_invalid_rrf_config(options):
    """拒绝非有限或负权重、全部零权重和非法候选数。"""
    with pytest.raises(ValueError):
        RRFConfig(**options)


def test_empty_modes_and_failures(index, monkeypatch):
    """区分空结果和错误，验证单路异常保留并检查非法参数。"""
    vector = VectorRetriever(index)
    keyword = BM25Retriever(index)
    hybrid = HybridRetriever(vector, keyword)
    with pytest.raises(ValueError):
        hybrid.search(" ")
    with pytest.raises(ValueError):
        hybrid.search("Q", mode="unknown")
    with pytest.raises(ValueError):
        keyword.search("Q", metadata_filter={"chip_model": None})
    hits = hybrid.search("INVALID_ASCII")
    assert hits and all(hit.keyword is None for hit in hits)
    assert hybrid.search("Q", metadata_filter={"source": "missing"}) == []
    with monkeypatch.context() as patch:
        patch.setattr(index.embeddings, "embed_query", Mock(side_effect=EmbeddingError("模拟超时", code="timeout")))
        assert hybrid.search(FUNCTION, mode="keyword")
        with pytest.raises(EmbeddingError, match="模拟超时"):
            hybrid.search(FUNCTION)
    monkeypatch.setattr(index, "get_documents", Mock(side_effect=VectorStoreError("模拟读库失败")))
    with pytest.raises(VectorStoreError, match="模拟读库失败"):
        hybrid.search(FUNCTION)


def test_cli_comparison_reuses_vector_query(index, monkeypatch, capsys):
    """三模式对比使用同一查询，显示路线名称、分数类型及来源。"""
    settings = EmbeddingSettings(api_key="test-only", base_url="https://mock.invalid/v1", model="mock-bm25")
    monkeypatch.setattr(compare, "load_rag_settings", lambda: (settings, index.settings))
    monkeypatch.setattr(compare, "EmbeddingClient", lambda _: index.embeddings)
    assert compare.main([FUNCTION, "--top-k", "2", "--source", "sample.md"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert [line.split()[0] for line in lines if not line.startswith("{")] == ["vector", "keyword", "hybrid"]
    rows = [json.loads(line) for line in lines if line.startswith("{")]
    assert {row["score_type"] for row in rows} == {"squared_l2_distance", "bm25_plus", "rrf"}
    assert {row["metadata"]["source"] for row in rows} == {"sample.md"}
    assert index.embeddings.query_count == 1
    assert compare.main([FUNCTION, "--vector-weight", "-1"]) == 1
