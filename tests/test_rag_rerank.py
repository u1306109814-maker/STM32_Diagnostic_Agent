"""使用内存 HTTP 和模拟混合候选验证 Cohere 协议及结果控制。"""

import json
from unittest.mock import Mock

import httpx
import pytest

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.rag import rerank_check
from stm32_diagnostic_agent.rag.hybrid import FusedResult, RankedScore
from stm32_diagnostic_agent.rag.rerank_settings import CohereSettings, ResultControls, load_rerank_settings
from stm32_diagnostic_agent.rag.reranker import CohereReranker, RerankError
from stm32_diagnostic_agent.rag.result_control import RerankedRetriever


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    """隔离第 4.5 步的本地配置。"""
    for field in [*ResultControls.model_fields, *CohereSettings.model_fields]:
        monkeypatch.delenv(f"RERANK_{field.upper()}", raising=False)


@pytest.fixture
def hybrid():
    """构造重复文本、超预算候选及多路原始分数。"""
    retriever = Mock()
    retriever.search.return_value = [
        FusedResult("a", "中🙂", 0.04, {"source": "a.md", "section_path": ["标题"], "page": None},
                    vector=RankedScore(1, 0.4, "squared_l2_distance")),
        FusedResult("b", "中🙂", 0.03, {"source": "b.md"},
                    keyword=RankedScore(1, 3.1, "bm25_plus")),
        FusedResult("long", "较长的完整段落", 0.02, {"source": "long.md"}),
        FusedResult("short", "字", 0.01, {"source": "short.md"}),
    ]
    return retriever


@pytest.fixture
def settings():
    """提供仅用于内存 HTTP 的 Cohere 模拟配置。"""
    return CohereSettings(api_key="test-only-key")


def test_protocol_and_selection(hybrid, settings):
    """乱序响应以索引关联、阈值包含边界、去重保留重排靠前块。"""
    def respond(request):
        """检查请求只发送查询、模型和候选正文，输出模拟分数。"""
        assert str(request.url) == "https://api.cohere.com/v2/rerank"
        assert request.headers["Authorization"] == "Bearer test-only-key"
        assert request.extensions["timeout"]["read"] == 30
        assert json.loads(request.content) == {
            "model": settings.model, "query": "问题", "documents": ["中🙂", "中🙂", "较长的完整段落", "字"],
            "top_n": 4,
        }
        return httpx.Response(200, json={"results": [
            {"index": 3, "relevance_score": 0.5}, {"index": 0, "relevance_score": 0.7},
            {"index": 2, "relevance_score": 0.8}, {"index": 1, "relevance_score": 0.9},
        ]})

    controls = ResultControls(enabled=True, top_k=2, score_threshold=0.5, max_chars=3)
    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = RerankedRetriever(hybrid, controls, CohereReranker(settings, client)).search(
            " 问题 ", metadata_filter={"source": "b.md"},
        )
    hybrid.search.assert_called_once_with(" 问题 ", top_k=20, metadata_filter={"source": "b.md"})
    assert result.status == "applied" and result.used_chars == 3
    assert [item.hit.chunk_id for item in result.ranked] == ["b", "long", "a", "short"]
    assert [item.hit.chunk_id for item in result.results] == ["b", "short"]
    item = result.results[0]
    assert item.hit is hybrid.search.return_value[1]
    assert item.hit.keyword.score == 3.1 and item.hit.score == 0.03
    assert item.rerank == RankedScore(1, 0.9, "cohere_relevance") and item.retrieval_rank == 2
    assert result.ranked[2].hit.metadata == {"source": "a.md", "section_path": ["标题"], "page": None}
    assert [hit.chunk_id for hit in item.equivalent_hits] == ["a"]
    from stm32_diagnostic_agent.rag.context import ContextBuilder
    context = ContextBuilder().build(result.results)
    assert context.sources["S1"].metadata["equivalent_sources"][0]["chunk_id"] == "a"


def test_disabled_empty_and_top_k(hybrid):
    """关闭时保留 RRF 顺序，支持关闭去重，空候选直接返回。"""
    reranker = Mock()
    controls = ResultControls(top_k=2, candidate_k=4, deduplicate=False, score_threshold=1)
    retriever = RerankedRetriever(hybrid, controls, reranker)
    output = retriever.search("问题")
    assert output.status == "disabled" and output.results == output.before[:2]
    hybrid.search.return_value = []
    assert retriever.search("问题").status == "empty"
    reranker.rerank.assert_not_called()
    with pytest.raises(ValueError):
        RerankedRetriever(hybrid, ResultControls(enabled=True))


def test_rerank_redacts_query_and_document(settings):
    def respond(request):
        body = json.loads(request.content)
        assert "sk-test-only-1234567890" not in body["query"]
        assert "13800138000" not in body["documents"][0]
        assert "诊断" in body["query"] and "电压" in body["documents"][0]
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        result = CohereReranker(settings, client).rerank(
            "诊断 api_key=sk-test-only-1234567890", ["电压 手机号13800138000"],
        )
    assert result[0].index == 0


@pytest.mark.parametrize("rows", [
    [],
    [{"index": 4, "relevance_score": 1}],
    [{"index": True, "relevance_score": 1}],
    [{"index": 0, "relevance_score": 1}, {"index": 0, "relevance_score": 0}],
    [{"index": 0, "relevance_score": 1.5}],
    [{"index": 0, "relevance_score": "nan"}],
    [{"index": 0, "relevance_score": True}],
    [{"index": 0}],
])
def test_invalid_results_error_or_fallback(hybrid, settings, rows):
    """缺失或异常响应失败，显式降级保留 RRF 顺序及安全错误类型。"""
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"results": rows}))
    with httpx.Client(transport=transport) as client:
        adapter = CohereReranker(settings, client)
        with pytest.raises(RerankError, match="重排序|Rerank") as caught:
            RerankedRetriever(hybrid, ResultControls(enabled=True), adapter).search("问题")
        assert caught.value.code == "invalid_response"
        options = ResultControls(enabled=True, on_error="rrf", score_threshold=1, top_k=1)
        output = RerankedRetriever(hybrid, options, adapter).search("问题")
        assert output.status == "fallback" and output.error_code == "invalid_response"
        assert len(output.results) == 1
        assert output.results[0].hit is output.before[0].hit
        assert output.results[0].retrieval_rank == output.before[0].retrieval_rank
        assert output.results[0].rerank is None
        assert [hit.chunk_id for hit in output.results[0].equivalent_hits] == ["b"]


@pytest.mark.parametrize(("failure", "code"), [("timeout", "timeout"), ("connection", "request"), ("status", "http_status")])
def test_api_failure_is_safe(hybrid, settings, failure, code):
    """网络及 HTTP 错误报告分类，不回显异常或服务响应中的秘密。"""
    def respond(request):
        """模拟超时、断线或供应商拒绝。"""
        if failure == "timeout":
            raise httpx.ReadTimeout("test-only-key", request=request)
        if failure == "connection":
            raise httpx.ConnectError("test-only-key", request=request)
        return httpx.Response(401, text="test-only-key")

    with httpx.Client(transport=httpx.MockTransport(respond)) as client:
        adapter = CohereReranker(settings, client)
        output = RerankedRetriever(hybrid, ResultControls(enabled=True, on_error="rrf"), adapter).search("问题")
    assert output.status == "fallback" and output.error_code == code
    assert "test-only-key" not in output.error_message


def test_threshold_excludes_lower_scores_and_keeps_ties(hybrid):
    """并列保留原 RRF 相对顺序，阈值以下结果不进入最终列表。"""
    from stm32_diagnostic_agent.rag.reranker import RerankScore

    reranker = Mock(score_type="mock_relevance")
    reranker.rerank.return_value = [RerankScore(i, value) for i, value in enumerate((0, 0, 0.8, 0.8))]
    output = RerankedRetriever(
        hybrid, ResultControls(enabled=True, score_threshold=0.8), reranker,
    ).search("问题")
    assert [item.hit.chunk_id for item in output.results] == ["long", "short"]


@pytest.mark.parametrize("settings", [
    {"candidate_k": 0}, {"candidate_k": 1001}, {"candidate_k": 2, "top_k": 3},
    {"max_chars": 0}, {"score_threshold": float("inf")}, {"on_error": "ignore"},
])
def test_invalid_controls(settings):
    """拒绝非法数量、预算、阈值及错误策略。"""
    with pytest.raises(ValueError):
        ResultControls(**settings)


def test_environment(tmp_path, monkeypatch):
    """先验证关闭无需密钥，再验证独立配置和进程优先级。"""
    path = tmp_path / ".env"
    path.write_text(
        "RERANK_ENABLED=false\nRERANK_API_KEY=test-only-key\nRERANK_TIMEOUT=12\nRERANK_SCORE_THRESHOLD=\n",
        encoding="utf-8",
    )
    assert load_rerank_settings(path)[1] is None
    monkeypatch.setenv("RERANK_TIMEOUT", "8")
    controls, cfg = load_rerank_settings(path, enabled=True)
    assert controls.score_threshold is None and cfg.timeout == 8
    assert "test-only-key" not in repr(cfg)
    monkeypatch.setenv("RERANK_BASE_URL", "https://mock.invalid/v2/rerank")
    with pytest.raises(ConfigurationError, match="Rerank 配置无效"):
        load_rerank_settings(path, enabled=True)


def test_retrieval_error_not_degraded():
    """仅供应商错误允许降级，原检索参数或存储异常直接传播。"""
    hybrid = Mock()
    hybrid.search.side_effect = ValueError("查询文本不能为空")
    reranker = Mock()
    with pytest.raises(ValueError, match="查询文本不能为空"):
        RerankedRetriever(hybrid, ResultControls(enabled=True, on_error="rrf"), reranker).search(" ")
    reranker.rerank.assert_not_called()


def test_cli_disabled(hybrid, monkeypatch, capsys):
    """命令行输出前后顺序、来源及最终数量，关闭时不构造适配器。"""
    from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings

    embedding = EmbeddingSettings(api_key="test-embedding", base_url="https://mock.invalid", model="mock")
    monkeypatch.setattr(rerank_check, "load_rerank_settings", lambda **_: (ResultControls(top_k=1), None))
    monkeypatch.setattr(rerank_check, "load_rag_settings", lambda: (embedding, ChromaSettings()))
    for name in ("ChromaIndex", "EmbeddingClient", "VectorRetriever", "BM25Retriever"):
        monkeypatch.setattr(rerank_check, name, Mock())
    monkeypatch.setattr(rerank_check, "HybridRetriever", Mock(return_value=hybrid))
    adapter = Mock()
    monkeypatch.setattr(rerank_check, "CohereReranker", adapter)
    assert rerank_check.main(["问题", "--no-rerank"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "disabled"
    assert output["before"][0]["hit"]["metadata"]["source"] == "a.md"
    assert len(output["results"]) == 1
    adapter.assert_not_called()


def test_siliconflow_config_and_cli_routing(tmp_path, hybrid, monkeypatch, capsys):
    """按官方根地址选中硅基流动，验证请求路径、响应及来源绑定。"""
    from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings

    env = tmp_path / ".env"
    env.write_text(
        "RERANK_ENABLED=false\nRERANK_API_KEY=test-rerank\n"
        "RERANK_BASE_URL=https://api.siliconflow.cn\nRERANK_MODEL=BAAI/bge-reranker-v2-m3\n",
        encoding="utf-8",
    )
    embedding = EmbeddingSettings(api_key="test-embedding", base_url="https://mock.invalid", model="mock")
    monkeypatch.setattr(rerank_check, "load_rerank_settings", lambda **kw: load_rerank_settings(env, **kw))
    monkeypatch.setattr(rerank_check, "load_rag_settings", lambda: (embedding, ChromaSettings()))
    for name in ("ChromaIndex", "EmbeddingClient", "VectorRetriever", "BM25Retriever"):
        monkeypatch.setattr(rerank_check, name, Mock())
    monkeypatch.setattr(rerank_check, "HybridRetriever", Mock(return_value=hybrid))

    def respond(request):
        """模拟官方响应，确认请求使用独立密钥和 /v1 路由。"""
        assert str(request.url) == "https://api.siliconflow.cn/v1/rerank"
        assert request.headers["Authorization"] == "Bearer test-rerank"
        body = json.loads(request.content)
        assert body["model"] == "BAAI/bge-reranker-v2-m3"
        assert body["top_n"] == len(body["documents"]) == 4
        return httpx.Response(200, json={"results": [
            {"index": index, "relevance_score": score}
            for index, score in enumerate([0.4, 0.9, 0.6, 0.3])
        ]})

    client = httpx.Client(transport=httpx.MockTransport(respond))
    monkeypatch.setattr(rerank_check.httpx, "Client", lambda: client)
    assert rerank_check.main(["问题", "--rerank"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "applied"
    assert output["results"][0]["hit"]["metadata"]["source"] == "b.md"
    assert output["results"][0]["rerank"]["score_type"] == "siliconflow_relevance"
