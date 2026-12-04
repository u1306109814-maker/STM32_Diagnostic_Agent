"""用临时真实知识索引和模拟模型验收两条面向用户的完整链路。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, ToolMessage

from stm32_diagnostic_agent.agent import diagnose
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.rag import ask, build
from stm32_diagnostic_agent.rag.rerank_settings import ResultControls
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings
from stm32_diagnostic_agent.schemas import DiagnosisAnalysis
from stm32_diagnostic_agent.tools import knowledge


@pytest.fixture
def local_index(tmp_path, monkeypatch, capsys):
    """走建库 CLI，从仓库模拟资料加载切分，并重开临时持久化索引。"""
    source = Path(__file__).resolve().parents[1] / "data" / "knowledge"
    settings = EmbeddingSettings(api_key="test-only", base_url="https://mock.invalid", model="offline")
    storage = ChromaSettings(persist_directory=tmp_path / "chroma")
    embedding = Mock()
    embedding.embed_documents.side_effect = lambda texts: [[1.0, 0.0] for _ in texts]
    embedding.embed_query.return_value = [1.0, 0.0]
    for module in (build, ask, knowledge):
        monkeypatch.setattr(module, "load_rag_settings", lambda: (settings, storage))
        monkeypatch.setattr(module, "EmbeddingClient", lambda _: embedding)
    for module in (ask, knowledge):
        monkeypatch.setattr(module, "load_rerank_settings", Mock(return_value=(ResultControls(top_k=1), None)))
    assert build.main(["build", "--knowledge-dir", str(source)]) == 0
    outcome = json.loads(capsys.readouterr().out)
    assert outcome["count"] == outcome["reloaded_count"] > 0
    embedding.reset_mock()
    return embedding


def _calls(*entries):
    """将测试预定的工具调用编入一条模型消息。"""
    return AIMessage(content="", tool_calls=[
        {"name": name, "id": call_id, "args": args} for name, call_id, args in entries
    ])


def test_independent_rag_cli_with_persisted_knowledge(local_index, monkeypatch, capsys):
    """独立问答从真实 Chroma 与 BM25 检索模拟资料并恢复引用。"""
    llm = Mock(return_value=AIMessage(content="模拟启动情况见 [S1]。"))
    monkeypatch.setattr(ask, "_invoke_llm", llm)
    assert ask.main(["STM32 启动无输出", "--source", "simulated_startup.md", "--show-context"]) == 0
    output = json.loads(capsys.readouterr().out)
    assert output["status"] == "answered" and output["citations"]["status"] == "valid"
    citation, = output["citations"]["cited"]
    assert citation["metadata"]["source"] == "simulated_startup.md"
    assert citation == output["context"]["sources"]["S1"]
    local_index.embed_query.assert_called_once()
    local_index.embed_documents.assert_not_called()
    llm.assert_called_once()


@pytest.mark.parametrize("has_knowledge", [True, False])
def test_diagnosis_cli_uses_dependent_tools_and_real_local_index(local_index, monkeypatch, capsys, has_knowledge):
    """模型根据已回传编号发起读数，知识充足和不足分别输出可验证状态。"""
    llm = Mock()

    def invoke(messages, *, tools):
        """按历史阶段生成调用，第二轮读取上一轮返回的设备 ID。"""
        replies = [msg for msg in messages if isinstance(msg, ToolMessage)]
        if not replies:
            return _calls(("get_device_id", "id", {"device_name": "控制板 B"}))
        if len(replies) == 1:
            device_id = json.loads(replies[0].content)["device_id"]
            return _calls(
                ("read_voltage", "volts", {"device_id": device_id}),
                ("read_temperature", "temp", {"device_id": device_id}),
                ("read_fault_code", "fault", {"device_id": device_id}),
                ("search_knowledge", "kb", {"query": "STM32 启动无输出",
                 "source": "simulated_startup.md" if has_knowledge else "missing.md"}),
            )
        assert [item.tool_call_id for item in replies] == ["id", "volts", "temp", "fault", "kb"]
        return AIMessage(content="已收到设备读数及检索回执。")

    llm.invoke.side_effect = invoke
    llm.invoke_structured.return_value = DiagnosisAnalysis(
        risk_level="medium", possible_causes=["供电异常待排查"],
        troubleshooting=["核对模拟资料"], summary="模拟诊断", data_insufficient=False,
        reference_ids=["S1"] if has_knowledge else [],
    )
    monkeypatch.setattr(diagnose, "load_settings", Mock())
    monkeypatch.setattr(diagnose, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(diagnose, "LLMClient", lambda _: llm)
    assert diagnose.main(["检查控制板 B"]) == (0 if has_knowledge else 2)
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == ("completed" if has_knowledge else "partial")
    assert report["data_insufficient"] is not has_knowledge
    reading, = report["devices"]
    assert reading["simulated"] and reading["device_id"] == "SIM-002"
    assert (reading["temperature_c"], reading["voltage_v"], reading["fault_code"]) == (87.6, 2.8, "MOCK_OVERTEMP")
    assert report["analysis"]["risk_level"] == ("medium" if has_knowledge else "unknown")
    if has_knowledge:
        evidence, = report["evidence_sources"]
        assert report["references"] == [evidence] and evidence["metadata"]["source"] == "simulated_startup.md"
        local_index.embed_query.assert_called_once()
    else:
        assert report["references"] == report["evidence_sources"] == []
        local_index.embed_query.assert_not_called()
    local_index.embed_documents.assert_not_called()
    assert llm.invoke.call_count == 3
    llm.invoke_structured.assert_called_once()


def test_diagnosis_cli_for_missing_simulated_device(monkeypatch, capsys):
    """不存在的设备不能进入报告事实，也不触发无依据的分析请求。"""
    llm = Mock()
    llm.invoke.side_effect = [
        _calls(("get_device_id", "missing", {"device_name": "不存在的控制板"})),
        AIMessage(content="没有匹配的模拟设备。"),
    ]
    monkeypatch.setattr(diagnose, "load_settings", Mock())
    monkeypatch.setattr(diagnose, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(diagnose, "LLMClient", lambda _: llm)
    assert diagnose.main(["检查不存在的控制板"]) == 2
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "partial" and report["agent_status"] == "completed"
    assert report["devices"] == report["observations"] == report["references"] == []
    assert report["analysis"] is None and report["issues"][0]["code"] == "device_not_found"
    llm.invoke_structured.assert_not_called()
