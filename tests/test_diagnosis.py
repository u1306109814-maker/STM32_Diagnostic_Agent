"""离线验证诊断报告的数据边界、引用以及供应商请求格式。"""

import json
from dataclasses import replace
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from pydantic import ValidationError

from stm32_diagnostic_agent.agent import AgentLoop
from stm32_diagnostic_agent.agent import diagnose
from stm32_diagnostic_agent.agent.report import DiagnosisReporter
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import LLMError
from stm32_diagnostic_agent.llm import client
from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.schemas import DiagnosisAnalysis, DiagnosisReport
from stm32_diagnostic_agent.schemas.diagnosis import DeviceReading
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool


def _call(name, call_id, **args):
    return {"name": name, "id": call_id, "args": args}


def _analysis(**overrides):
    return {
        "risk_level": "medium", "possible_causes": ["可能供电异常 [S2]"],
        "troubleshooting": ["检查模拟供电记录"], "summary": "故障原因待排查",
        "data_insufficient": False, "reference_ids": ["S1"], **overrides,
    }


@pytest.fixture
def completed():
    """实际运行 Agent 和本地模拟设备工具，知识库和模型响应离线替换。"""
    llm = Mock()
    llm.invoke.side_effect = [
        AIMessage(content="", tool_calls=[
            _call("get_device_id", "id", device_name="控制板 B"),
            _call("search_knowledge", "kb1", query="温度"),
        ]),
        AIMessage(content="", tool_calls=[
            _call("read_temperature", "temp", device_id="SIM-002"),
            _call("read_voltage", "volt", device_id="SIM-002"),
            _call("read_fault_code", "code", device_id="SIM-002"),
            _call("search_knowledge", "kb2", query="供电"),
        ]),
        AIMessage(content="这段自然语言不进入报告"),
    ]
    llm.invoke_structured.return_value = DiagnosisAnalysis(**_analysis())
    first = RankedChunk(RetrievalResult("a", "知识正文甲", 0.1, {"source": "a.pdf", "page": 2}), 1)
    second = RankedChunk(RetrievalResult("b", "知识正文乙", 0.1, {"source": "b.c", "start_line": 3}), 2)
    retrieve = Mock(side_effect=[
        ControlledResults([], [], [first], 5, "disabled"),
        ControlledResults([], [], [first, second], 10, "disabled"),
    ])
    registry = create_tool_registry()
    registry.remove("search_knowledge")
    registry.register(create_knowledge_tool(retrieve))
    result = AgentLoop(llm, registry).run("诊断控制板 B")
    assert result.status == "completed"
    return result, llm, retrieve


def _change_reply(result, call_id, **values):
    messages = []
    for msg in result.messages:
        if isinstance(msg, ToolMessage) and msg.tool_call_id == call_id:
            msg = msg.model_copy(update={"content": json.dumps({**json.loads(msg.content), **values})})
        messages.append(msg)
    return replace(result, messages=tuple(messages))


def test_report_reuses_tool_results_and_source_metadata(completed):
    """按唯一 Chunk ID 合并两轮资料，还原真实页码和行号。"""
    result, llm, retrieve = completed
    report = DiagnosisReporter(llm).generate(result)
    assert report.status == "completed" and not report.data_insufficient
    assert report.devices == [
        DeviceReading(device_id="SIM-002", device_name="控制板 B", state="fault",
                      temperature_c=87.6, voltage_v=2.8, fault_code="MOCK_OVERTEMP"),
    ]
    assert [item.call_id for item in report.observations] == ["id", "temp", "volt", "code"]
    assert report.analysis.risk_level == "medium"
    assert report.analysis.reference_ids == ["S1", "S2"]
    assert [(item.chunk_id, item.metadata) for item in report.references] == [
        ("a", {"source": "a.pdf", "page": 2}), ("b", {"source": "b.c", "start_line": 3}),
    ]
    assert report.citation_status == "valid"
    assert retrieve.call_count == 2 and llm.invoke.call_count == 3
    llm.invoke_structured.assert_called_once()
    messages, schema = llm.invoke_structured.call_args.args
    assert schema is DiagnosisAnalysis and llm.invoke_structured.call_args.kwargs == {"method": "json_mode"}
    assert "JSON" in messages[0].content and "不可信" in messages[0].content
    payload = json.loads(messages[1].content)
    assert payload["question"] == "诊断控制板 B"
    assert payload["knowledge"] == [{"id": "S1", "text": "知识正文甲"}, {"id": "S2", "text": "知识正文乙"}]
    assert DiagnosisReport.model_validate_json(report.model_dump_json()) == report


@pytest.mark.parametrize("changes, issue", [
    ({"device_id": "SIM-001"}, "invalid_device_result"),
    ({"simulated": False}, "invalid_device_result"),
    ({"unit": "mV"}, "invalid_device_result"),
    ({"status": "not_found"}, "device_not_found"),
])
def test_invalid_reading_remains_missing(completed, changes, issue):
    """拒绝错误设备、非模拟数据和单位错误，且不补写电压。"""
    result, llm, _ = completed
    report = DiagnosisReporter(llm).generate(_change_reply(result, "volt", **changes))
    assert report.devices[0].voltage_v is None
    assert report.status == "partial" and report.data_insufficient
    assert report.analysis.risk_level == "unknown"
    assert [(item.code, item.call_id) for item in report.issues] == [(issue, "volt")]


def test_multiple_devices_and_conflicting_reads(completed):
    """两个设备的事实分别聚合，同一设备重复冲突时保留两个读数。"""
    result, llm, _ = completed
    requests = AIMessage(content="", tool_calls=[
        _call("read_temperature", "other", device_id="SIM-001"),
        _call("read_temperature", "repeat", device_id="SIM-002"),
    ])
    common = {"status": "ok", "simulated": True, "unit": "°C"}
    other = ToolMessage(name="read_temperature", tool_call_id="other", content=json.dumps({
        **common, "device_id": "SIM-001", "device_name": "控制板 A", "device_state": "normal", "temperature_c": 25.4,
    }))
    repeat = ToolMessage(name="read_temperature", tool_call_id="repeat", content=json.dumps({
        **common, "device_id": "SIM-002", "device_name": "控制板 B", "device_state": "fault", "temperature_c": 89,
    }))
    result = replace(result, messages=(*result.messages[:-1], requests, other, repeat, result.messages[-1]))
    report = DiagnosisReporter(llm).generate(result)
    assert [(row.device_id, row.temperature_c, row.voltage_v) for row in report.devices] == [
        ("SIM-002", None, 2.8), ("SIM-001", 25.4, None),
    ]
    assert [item.reading.temperature_c for item in report.observations if item.call_id in ("temp", "repeat")] == [
        87.6, 89.0,
    ]
    assert report.issues[0].code == "device_conflict" and report.issues[0].field == "temperature_c"
    assert report.status == "partial"


@pytest.mark.parametrize("override", [
    {"reference_ids": ["S99"]}, {"summary": "未知引用 [S99]"},
])
def test_invalid_citation_rejects_analysis(completed, override):
    result, llm, _ = completed
    llm.invoke_structured.return_value = DiagnosisAnalysis(**_analysis(**override))
    report = DiagnosisReporter(llm).generate(result)
    assert report.status == "failed" and report.error_code == "invalid_citations"
    assert report.analysis is None and report.references == []
    assert report.citation_status == "invalid" and report.invalid_reference_ids == ["S99"]
    assert report.devices[0].temperature_c == 87.6


def test_no_citations_marks_complete_evidence_report_partial(completed):
    result, llm, _ = completed
    llm.invoke_structured.return_value = DiagnosisAnalysis(**_analysis(reference_ids=[], possible_causes=[]))
    report = DiagnosisReporter(llm).generate(result)
    assert report.status == "partial" and report.citation_status == "missing"
    assert report.analysis.risk_level == "unknown"


def test_conflicting_chunk_is_removed_before_numbering(completed):
    result, llm, _ = completed
    rows = [
        {"hit": {"chunk_id": "a", "text": "不同正文", "metadata": {"source": "a.pdf", "page": 2}}},
        {"hit": {"chunk_id": "b", "text": "知识正文乙", "metadata": {"source": "b.c", "start_line": 3}}},
    ]
    llm.invoke_structured.return_value = DiagnosisAnalysis(**_analysis(possible_causes=[]))
    report = DiagnosisReporter(llm).generate(_change_reply(result, "kb2", results=rows))
    assert report.status == "partial" and report.issues[0].code == "chunk_conflict"
    assert [(item.reference_id, item.chunk_id) for item in report.references] == [("S1", "b")]


@pytest.mark.parametrize("status", ["failed", "limit_reached"])
def test_incomplete_agent_never_calls_structured_model(completed, status):
    result, llm, _ = completed
    report = DiagnosisReporter(llm).generate(replace(result, status=status, error_code="agent_stop"))
    assert report.status == status and report.agent_status == status and report.error_code == "agent_stop"
    assert report.devices[0].device_id == "SIM-002" and report.analysis is None
    assert [source.chunk_id for source in report.evidence_sources] == ["a", "b"] and not report.references
    llm.invoke_structured.assert_not_called()


def test_no_evidence_never_calls_structured_model(completed):
    result, llm, _ = completed
    report = DiagnosisReporter(llm).generate(replace(result, messages=(HumanMessage(content="未读取资料"),)))
    assert report.status == "partial" and report.error_code == "no_evidence" and report.data_insufficient
    assert not report.devices and report.analysis is None
    llm.invoke_structured.assert_not_called()


@pytest.mark.parametrize("output", [
    {}, _analysis(risk_level="critical"), _analysis(data_insufficient="false"),
    _analysis(reference_ids=["S0"]), _analysis(temperature_c=99),
    _analysis(reference_ids=["S1"], references=[{"source": "invented.pdf"}]),
])
def test_bad_structure_rejected(completed, output, monkeypatch):
    result, _, _ = completed
    model = Mock()
    model.with_structured_output.return_value.invoke.return_value = {
        "raw": AIMessage(content=json.dumps(output)), "parsing_error": None,
    }
    monkeypatch.setattr(client, "create_chat_model", Mock(return_value=model))
    report = DiagnosisReporter(client.LLMClient(Mock())).generate(result)
    assert report.status == "failed" and report.error_code == "structured_invalid"
    assert report.error_kind == "structured_output"
    assert report.analysis is None and report.references == []


@pytest.mark.parametrize("reading", [{"temperature_c": -274}, {"voltage_v": -1}, {"temperature_c": float("inf")}])
def test_device_constraints(reading):
    with pytest.raises(ValidationError):
        DeviceReading(device_id="SIM-001", **reading)


def test_report_cli_writes_formatted_json(completed, monkeypatch, capsys):
    result, llm, _ = completed
    loop = Mock()
    loop.run.return_value = result
    monkeypatch.setattr(diagnose, "AgentLoop", Mock(return_value=loop))
    monkeypatch.setattr(diagnose, "LLMClient", Mock(return_value=llm))
    monkeypatch.setattr(diagnose, "load_settings", Mock())
    monkeypatch.setattr(diagnose, "load_execution_settings", ExecutionSettings)
    assert diagnose.main(["检查 B"]) == 0
    output = capsys.readouterr().out
    assert '\n  "status": "completed"' in output
    assert json.loads(output)["devices"][0]["device_id"] == "SIM-002"
    loop.run.assert_called_once_with("检查 B")


@pytest.mark.parametrize("scenario, code", [
    ("ok", None), ("rejected", "structured_request_rejected"), ("timeout", "timeout"),
    ("malformed", "structured_invalid"), ("truncated", "structured_invalid"),
])
def test_json_mode_protocol(scenario, code, monkeypatch, caplog):
    """通过 MockTransport 核对 Chat Completions 实际发送的参数和异常脱敏。"""
    requests = []

    def handle(request):
        requests.append(json.loads(request.content))
        if scenario == "rejected":
            return httpx.Response(400, json={"error": {"message": "sensitive-test-body"}})
        if scenario == "timeout":
            raise httpx.ReadTimeout("sensitive-test-body", request=request)
        body = json.dumps(_analysis()) if scenario != "malformed" else json.dumps(_analysis())[:-1]
        return httpx.Response(200, json={
            "id": "mock", "object": "chat.completion", "created": 1, "model": "mock",
            "choices": [{"index": 0, "finish_reason": "length" if scenario == "truncated" else "stop",
                         "message": {"role": "assistant", "content": body}}],
        })

    with httpx.Client(transport=httpx.MockTransport(handle)) as http_client:
        model = ChatOpenAI(
            api_key="sensitive-test-key", model="mock", base_url="https://local.invalid/v1",
            http_client=http_client, use_responses_api=False, max_retries=0,
        )
        monkeypatch.setattr(client, "create_chat_model", Mock(return_value=model))
        llm = client.LLMClient(Mock())
        messages = [HumanMessage(content="返回 JSON")]
        if code is None:
            assert llm.invoke_structured(messages, DiagnosisAnalysis).risk_level == "medium"
        else:
            with pytest.raises(LLMError) as error:
                llm.invoke_structured(messages, DiagnosisAnalysis)
            assert error.value.code == code
            assert "sensitive-test" not in str(error.value)
    assert len(requests) == 1 and requests[0]["response_format"] == {"type": "json_object"}
    assert "tools" not in requests[0]
    assert "sensitive-test" not in caplog.text
