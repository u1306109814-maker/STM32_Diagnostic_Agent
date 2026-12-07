"""离线验证真实诊断图、注入接口、来源约束与 CLI 安全输出。"""

import json
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import Mock

import pytest
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, START

from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.rag.context import ContextBuilder
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.rerank_settings import ResultControls
from stm32_diagnostic_agent.rag.reranker import RerankError
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex, VectorStoreError
from stm32_diagnostic_agent.tools import knowledge
from stm32_diagnostic_agent.workflow import build_diagnosis_workflow
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow.diagnosis import route_after_retrieval

_ORDER = ["validate_input", "retrieve_knowledge", "generate_diagnosis", "finalize"]
_NO_EVIDENCE_ORDER = ["validate_input", "retrieve_knowledge", "insufficient_evidence", "finalize"]
_QUERY = "启动后没有输出"


@pytest.fixture
def dependencies():
    """提供一个模拟知识块及带元数据的模型消息。"""
    chunk = RankedChunk(RetrievalResult(
        "chunk-1", "模拟资料：记录未收到输出", 0.1,
        {"source": "simulated_startup.md", "section_path": ["模拟现象"], "extra_field": "internal"},
    ), 1)
    retriever = Mock()
    retriever.search.return_value = ControlledResults([chunk], [chunk], [chunk], len(chunk.hit.text), "disabled")
    llm = Mock()
    llm.invoke.return_value = AIMessage(
        content="模拟现象可参考 [S1]。", id="diagnosis",
        response_metadata={"finish_reason": "stop", "model_name": "offline-test"},
        usage_metadata={"input_tokens": 10, "output_tokens": 6, "total_tokens": 16},
    )
    return llm, retriever, chunk


def test_graph_has_only_conditional_branches_after_retrieval(dependencies):
    """精确核对两条条件边和汇合点，排除额外固定边。"""
    llm, retriever, _ = dependencies
    graph = build_diagnosis_workflow(llm, retriever)
    edges = [(edge.source, edge.target, edge.conditional) for edge in graph.get_graph().edges]
    assert sorted(edges) == sorted([
        (START, "validate_input", False), ("validate_input", "retrieve_knowledge", False),
        ("retrieve_knowledge", "generate_diagnosis", True),
        ("retrieve_knowledge", "insufficient_evidence", True),
        ("generate_diagnosis", "finalize", False), ("insufficient_evidence", "finalize", False),
        ("finalize", END, False),
    ])


@pytest.mark.parametrize("has_evidence", [True, False])
def test_route_reads_context_without_mutating_state(dependencies, has_evidence):
    """两种路由均只读取上下文，即使原检索列表一直非空。"""
    _, _, chunk = dependencies
    context = ContextBuilder(6000 if has_evidence else 2).build([chunk])
    state = {
        "query": _QUERY, "retrieval_results": [chunk], "retrieval_status": "ok",
        "diagnosis_context": {"simulated": True, "symptom": _QUERY, "references": context},
        "visited_nodes": _ORDER[:2], "messages": [HumanMessage(content=_QUERY)],
    }
    before = deepcopy(state)
    assert route_after_retrieval(state) == ("has_evidence" if has_evidence else "no_evidence")
    assert state == before


def test_retrieval_is_injected_once_and_model_receives_reused_context(dependencies):
    """验证参数、图内消息、发给模型的证据及回溯来源都使用同一结果。"""
    llm, retriever, chunk = dependencies
    filters = {"source": "simulated_startup.md"}
    graph = build_diagnosis_workflow(llm, retriever, mode="hybrid", metadata_filter=filters)
    filters["source"] = "changed-after-build"
    result = graph.invoke({"query": f"  {_QUERY}  "})
    assert result["visited_nodes"] == _ORDER and result["status"] == "answered"
    retriever.search.assert_called_once_with(_QUERY, mode="hybrid", metadata_filter={"source": "simulated_startup.md"})
    llm.invoke.assert_called_once()
    assert llm.invoke.call_args.kwargs == {}
    system, human = llm.invoke.call_args.args[0]
    assert isinstance(system, SystemMessage) and "不可信" in system.content and "S1" in system.content
    assert isinstance(human, HumanMessage)
    payload = json.loads(human.content)
    assert payload["question"] == _QUERY
    assert payload["references"][0]["text"] == chunk.hit.text
    assert result["retrieval_results"] == [chunk] and result["diagnosis_context"]["simulated"] is True
    citation, = result["sources"].cited
    assert citation.metadata == chunk.hit.metadata and citation.chunk_id == chunk.hit.chunk_id
    saved_human, saved_ai = result["messages"]
    assert isinstance(saved_human, HumanMessage) and saved_human.content == _QUERY
    assert saved_ai is llm.invoke.return_value and saved_ai.usage_metadata["total_tokens"] == 16
    assert "internal" not in human.content
    assert "retriever" not in result and "llm" not in result


@pytest.mark.parametrize("reason", ["empty", "filtered", "context_budget"])
def test_no_usable_evidence_skips_model_and_keeps_status(dependencies, reason):
    """空召回、被筛选和上下文预算不足都能走到最终节点。"""
    llm, retriever, chunk = dependencies
    if reason == "empty":
        retriever.search.return_value = ControlledResults([], [], [], 0, "empty")
    elif reason == "filtered":
        retriever.search.return_value = ControlledResults([chunk], [chunk], [], 0, "disabled")
    graph = build_diagnosis_workflow(llm, retriever, context_builder=ContextBuilder(2))
    result = graph.invoke({"query": _QUERY})
    assert result["status"] == "insufficient" and result["visited_nodes"] == _NO_EVIDENCE_ORDER
    assert result["retrieval_status"] == ("ok" if reason == "context_budget" else reason)
    assert result["retrieval_results"] == ([chunk] if reason == "context_budget" else [])
    assert result["diagnosis_context"]["references"].sources == {}
    assert result["diagnosis_context"]["simulated"] is True
    assert result["result"].startswith("参考资料不足")
    assert result["sources"].status == "not_applicable" and result["sources"].cited == ()
    human, = result["messages"]
    assert human.content == _QUERY
    llm.invoke.assert_not_called()


@pytest.mark.parametrize("error", [
    EmbeddingError("private provider data", code="timeout"), RerankError("private provider data", code="http_status"),
    VectorStoreError("private provider data"),
])
def test_retrieval_failure_propagates_original_type(dependencies, error):
    """检索异常保持原分类，并阻止模型请求。"""
    llm, retriever, _ = dependencies
    retriever.search.side_effect = error
    with pytest.raises(type(error)) as raised:
        build_diagnosis_workflow(llm, retriever).invoke({"query": _QUERY})
    assert raised.value is error
    llm.invoke.assert_not_called()


@pytest.mark.parametrize(("message", "code"), [
    (AIMessage(content=" "), "empty_answer"),
    (AIMessage(content="半条诊断 [S1]", response_metadata={"finish_reason": "length"}), "incomplete_answer"),
    (AIMessage(content="", tool_calls=[{"name": "example", "args": {}, "id": "call-1"}]), "unexpected_tool_call"),
    (AIMessage(content="", invalid_tool_calls=[
        {"name": "example", "args": "{", "id": "call-1", "error": "invalid"},
    ]), "unexpected_tool_call"),
])
def test_model_output_validation(dependencies, message, code):
    """拒绝空文本、截断回答和意外工具调用。"""
    llm, retriever, _ = dependencies
    llm.invoke.return_value = message
    with pytest.raises(LLMError) as raised:
        build_diagnosis_workflow(llm, retriever).invoke({"query": _QUERY})
    assert raised.value.code == code
    llm.invoke.assert_called_once()


@pytest.mark.parametrize(("answer", "status"), [("引用了 [S99]", "invalid"), ("有结论但未引用", "missing")])
def test_invalid_citations_cannot_become_sources(dependencies, answer, status):
    """模型生成的编号只按本次 ContextBuilder 提交的来源校验。"""
    llm, retriever, _ = dependencies
    llm.invoke.return_value = AIMessage(content=answer)
    result = build_diagnosis_workflow(llm, retriever).invoke({"query": _QUERY})
    assert result["status"] == "failed" and result["sources"].status == status
    assert not result["sources"].cited and result["result"] != answer
    assert result["messages"][-1].content == answer


def test_model_can_report_insufficient_on_evidence_branch(dependencies):
    """模型判断证据不足仍保留实际走过的生成分支和原始回复。"""
    llm, retriever, _ = dependencies
    llm.invoke.return_value = AIMessage(content="参考资料不足，但已有模拟记录见 [S1]。")
    result = build_diagnosis_workflow(llm, retriever).invoke({"query": _QUERY})
    assert result["visited_nodes"] == _ORDER and result["status"] == "insufficient"
    assert result["sources"].status == "valid" and result["sources"].cited[0].reference_id == "S1"
    assert result["messages"][-1] is llm.invoke.return_value
    llm.invoke.assert_called_once()


def test_reused_graph_keeps_runs_independent(dependencies):
    """复用编译图时，第二轮不会继承第一轮的状态及消息。"""
    llm, retriever, _ = dependencies
    graph = build_diagnosis_workflow(llm, retriever)
    first = graph.invoke({"query": _QUERY})
    first["visited_nodes"].append("previous")
    retriever.search.return_value = ControlledResults([], [], [], 0, "empty")
    second = graph.invoke({"query": "下一问题"})
    assert second["visited_nodes"] == _NO_EVIDENCE_ORDER
    assert second["retrieval_results"] == [] and second["diagnosis_context"]["references"].sources == {}
    assert [message.content for message in second["messages"]] == ["下一问题"]
    llm.invoke.assert_called_once()


@pytest.fixture
def cli_dependencies(dependencies, monkeypatch):
    """替换真实入口的依赖获取边界，保留图的实际构建和执行。"""
    llm, retriever, chunk = dependencies
    monkeypatch.setattr(cli, "load_settings", Mock(return_value=object()))
    monkeypatch.setattr(cli, "LLMClient", Mock(return_value=llm))

    @contextmanager
    def open_fake(*, rerank):
        """返回给测试注入的只读检索接口。"""
        yield retriever

    factory = Mock(side_effect=open_fake)
    monkeypatch.setattr(cli, "open_knowledge_retriever", factory)
    return llm, retriever, chunk, factory


def test_real_cli_uses_options_and_serializes_only_safe_summary(cli_dependencies, capsys):
    """CLI 显示模型结论、来源位置和显式 Rerank 降级状态。"""
    _, retriever, chunk, factory = cli_dependencies
    retriever.search.return_value = ControlledResults([chunk], [chunk], [chunk], 1, "fallback", "timeout",
                                                      "private provider data")
    assert cli.main([_QUERY, "--real", "--mode", "keyword", "--rerank", "--source", "simulated_startup.md"]) == 0
    factory.assert_called_once_with(rerank=True)
    retriever.search.assert_called_once_with(_QUERY, mode="keyword", metadata_filter={"source": "simulated_startup.md"})
    captured = capsys.readouterr()
    result = json.loads(captured.out)
    source, = result["sources"]
    assert result["simulated"] and source["simulated"] and result["visited_nodes"] == _ORDER
    assert result["rerank_status"] == "fallback" and result["rerank_error_code"] == "timeout"
    assert source["metadata"] == {"source": "simulated_startup.md", "section_path": ["模拟现象"]}
    assert result["submitted_sources"] == result["sources"]
    assert all(text not in captured.out for text in ("private provider data", "extra_field", "不可信", chunk.hit.text))


@pytest.mark.parametrize("has_evidence", [True, False])
def test_real_cli_uses_shared_factory_with_local_index(tmp_path, monkeypatch, capsys, dependencies, has_evidence):
    """用真实本地 Chroma 验证真实入口的装配、混合查询和显式来源标记。"""
    llm, _, _ = dependencies
    settings = EmbeddingSettings(api_key="test-only", base_url="https://mock.invalid", model="offline")
    storage = ChromaSettings(persist_directory=tmp_path / "chroma")
    embedding = Mock()
    embedding.embed_documents.return_value = [[1.0, 0.0]]
    embedding.embed_query.return_value = [1.0, 0.0]
    index = ChromaIndex(storage, embedding, settings)
    index.upsert_documents([Document(
        id="integration", page_content="启动后没有输出：模拟故障记录",
        metadata={"source": "fixture.md", "simulated": True, "start_line": 3},
    )])
    embedding.reset_mock()
    controls = Mock(return_value=(ResultControls(), None))
    monkeypatch.setattr(knowledge, "load_rerank_settings", controls)
    monkeypatch.setattr(knowledge, "load_rag_settings", lambda: (settings, storage))
    monkeypatch.setattr(knowledge, "EmbeddingClient", lambda _: embedding)
    monkeypatch.setattr(cli, "load_settings", Mock(return_value=object()))
    monkeypatch.setattr(cli, "LLMClient", Mock(return_value=llm))
    options = ["--source", "fixture.md"] if has_evidence else ["--mode", "keyword", "--source", ".."]
    assert cli.main([_QUERY, "--real", "--no-rerank", *options]) == 0
    output = json.loads(capsys.readouterr().out)
    controls.assert_called_once_with(enabled=False)
    embedding.embed_documents.assert_not_called()
    if has_evidence:
        assert output["status"] == "answered" and output["rerank_status"] == "disabled"
        assert output["visited_nodes"] == _ORDER
        source, = output["sources"]
        assert source["chunk_id"] == "integration" and source["simulated"] is True
        assert source["metadata"]["start_line"] == 3
        embedding.embed_query.assert_called_once_with(_QUERY)
        llm.invoke.assert_called_once()
    else:
        assert output["status"] == "insufficient" and output["retrieval_status"] == "empty"
        assert output["visited_nodes"] == _NO_EVIDENCE_ORDER and output["simulated"] is True
        assert output["sources"] == output["submitted_sources"] == []
        assert output["citation_status"] == "not_applicable" and output["result"].startswith("参考资料不足")
        embedding.embed_query.assert_not_called()
        llm.invoke.assert_not_called()


@pytest.mark.parametrize(("stage", "code"), [
    ("configuration", "configuration"), ("retrieval", "retrieval:storage"), ("llm", "llm:authentication"),
])
def test_real_cli_displays_safe_error_without_exception_body(cli_dependencies, capsys, stage, code):
    """配置、存储和模型错误分别分类，CLI 隐藏底层异常正文。"""
    llm, retriever, _, _ = cli_dependencies
    if stage == "configuration":
        cli.load_settings.side_effect = ConfigurationError("private provider data")
    elif stage == "retrieval":
        retriever.search.side_effect = VectorStoreError("private provider data")
    else:
        llm.invoke.side_effect = LLMError("private provider data", code="authentication")
    assert cli.main([_QUERY, "--real"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and json.loads(captured.err) == {"status": "failed", "error": code}


def test_real_cli_serialization_failure_is_reported(cli_dependencies, monkeypatch, capsys):
    """序列化失败输出独立分类且不生成部分 JSON。"""
    monkeypatch.setattr(cli, "_diagnosis_output", lambda _: {"non_serializable": object()})
    assert cli.main([_QUERY, "--real"]) == 1
    captured = capsys.readouterr()
    assert captured.out == "" and json.loads(captured.err)["error"] == "output_serialization"


@pytest.mark.parametrize("arguments", [[" ", "--real"], [_QUERY, "--mode", "keyword"], [_QUERY, "--real", "--source", " "]])
def test_cli_rejects_invalid_arguments_before_config(arguments, monkeypatch, capsys):
    """拒绝空白真实请求和错误模式组合，配置保持未读取。"""
    load = Mock()
    monkeypatch.setattr(cli, "load_settings", load)
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)
    assert error.value.code == 2 and capsys.readouterr().out == ""
    load.assert_not_called()


def test_default_cli_does_not_load_real_dependencies(monkeypatch, capsys):
    """默认命令保持本地模拟并保留第 2.2 步消息输出。"""
    load = Mock()
    monkeypatch.setattr(cli, "load_settings", load)
    assert cli.main([_QUERY]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["visited_nodes"] == ["validate_input", "prepare_diagnosis", "finalize"]
    assert [message["type"] for message in output["messages"]] == ["human", "ai"]
    load.assert_not_called()
