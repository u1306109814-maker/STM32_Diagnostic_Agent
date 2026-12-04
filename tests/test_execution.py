"""离线验证请求次数、退避、截止时间及 Agent 安全退出。"""

import json
import ssl
from unittest.mock import Mock

import httpx
import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from stm32_diagnostic_agent.agent.loop import AgentLoop
from stm32_diagnostic_agent.agent.report import DiagnosisReporter
from stm32_diagnostic_agent.config import ExecutionSettings, load_execution_settings
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ConfigurationError, ErrorKind, LLMError
from stm32_diagnostic_agent.execution import Execution, execution_scope, request_failure, request_with_retry
from stm32_diagnostic_agent.llm import client as llm_module
from stm32_diagnostic_agent.rag import embeddings
from stm32_diagnostic_agent.rag.rerank_settings import CohereSettings, ResultControls
from stm32_diagnostic_agent.rag.reranker import CohereReranker
from stm32_diagnostic_agent.rag.result_control import RerankedRetriever
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.rag.settings import EmbeddingSettings
from stm32_diagnostic_agent.schemas import DiagnosisAnalysis
from stm32_diagnostic_agent.tools.catalog import create_tool_registry


class Clock:
    """模拟单调时钟，等待只推进计时数值。"""

    def __init__(self):
        self.now = 0.0
        self.waits = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


def _execution(**overrides):
    """返回独立的确定性执行范围。"""
    clock = Clock()
    options = {"retry_jitter": 0.5, **overrides}
    runtime = Execution(ExecutionSettings(**options), clock=clock, sleep=clock.sleep,
                        random_value=lambda: 0.5, wall_time=lambda: 0)
    return runtime, clock


def _calls(*entries):
    """构造一轮依次执行的关联调用。"""
    return AIMessage(content="", tool_calls=[
        {"name": name, "id": call_id, "args": args} for name, call_id, args in entries
    ])


def _chat_response(text):
    """生成兼容 Chat Completions 的固定成功响应。"""
    return httpx.Response(200, json={
        "id": "test", "model": "mock", "object": "chat.completion", "created": 1,
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": text}}],
    })


def test_settings_process_environment_overrides_file(tmp_path, monkeypatch):
    env_file = tmp_path / ".env"
    env_file.write_text("AGENT_TASK_TIMEOUT=7\nAGENT_MAX_RETRIES=0\n", encoding="utf-8")
    monkeypatch.setenv("AGENT_TASK_TIMEOUT", "9")
    policy = load_execution_settings(env_file)
    assert policy.task_timeout == 9 and policy.max_retries == 0
    monkeypatch.setenv("AGENT_RETRY_JITTER", "secret-invalid")
    with pytest.raises(ConfigurationError, match="AGENT_RETRY_JITTER") as error:
        load_execution_settings(env_file)
    assert "secret-invalid" not in str(error.value)


@pytest.mark.parametrize(("http_status", "kind", "total"), [
    (401, ErrorKind.AUTHENTICATION, 1), (403, ErrorKind.PERMISSION, 1),
    (400, ErrorKind.INVALID_ARGUMENTS, 1), (422, ErrorKind.INVALID_ARGUMENTS, 1),
    (500, ErrorKind.SERVER, 3), (501, ErrorKind.SERVER, 1),
    (429, ErrorKind.RATE_LIMIT, 3),
])
def test_llm_retry_policy_and_actual_http_attempts(settings, monkeypatch, caplog, http_status, kind, total):
    """经实际 LangChain/OpenAI SDK 核对单层尝试次数及脱敏。"""
    seen = []

    def handle(request):
        seen.append(request.extensions["timeout"]["read"])
        return httpx.Response(http_status, json={"error": {"message": "test-sensitive-body"}})

    runtime, clock = _execution(task_timeout=4)
    with httpx.Client(transport=httpx.MockTransport(handle)) as transport, execution_scope(runtime):
        # 走项目实际构造函数，测试 SDK 的 max_retries=0，而非测试工厂注入策略。
        monkeypatch.setattr(llm_module, "ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=transport))
        client = llm_module.LLMClient(settings)
        result = AgentLoop(client, create_tool_registry(), execution_settings=runtime.settings).run("离线请求")

    assert result.status == "failed" and result.error_kind == kind and result.http_status == http_status
    assert result.model_rounds == 1 and result.model_request_attempts == result.request_attempts == total
    assert len(seen) == total and result.retry_attempts == total - 1
    assert seen == ([4, 3.375, 2.125] if total == 3 else [4])
    assert clock.waits == ([0.625, 1.25] if total == 3 else [])
    assert "test-sensitive-body" not in caplog.text


@pytest.mark.parametrize("header", ["2", "Thu, 01 Jan 1970 00:00:02 GMT"])
def test_retry_after_seconds_and_http_date(header):
    """服务器要求的等待时间大于本地退避时遵从服务器。"""
    runtime, clock = _execution()
    with httpx.Client(transport=httpx.MockTransport(
        Mock(side_effect=[httpx.Response(429, headers={"Retry-After": header}), httpx.Response(200)]),
    )) as client, execution_scope(runtime):
        def request(timeout):
            return client.get("https://mock.invalid", timeout=timeout).raise_for_status()
        assert request_with_retry("rerank", 10, request).status_code == 200
    assert clock.waits == [2]
    assert runtime.retries[0].kind == ErrorKind.RATE_LIMIT


@pytest.mark.parametrize(("budget", "header", "max_delay"), [(120, "15", 8), (1, "2", 8)])
def test_retry_after_outside_wait_limit_does_not_retry(budget, header, max_delay):
    runtime, clock = _execution(task_timeout=budget, retry_max_delay=max_delay)
    response = httpx.Response(429, headers={"Retry-After": header}, request=httpx.Request("GET", "https://mock.invalid"))
    request = Mock(side_effect=httpx.HTTPStatusError("限流", request=response.request, response=response))
    with execution_scope(runtime), pytest.raises(httpx.HTTPStatusError):
        request_with_retry("llm", 30, request)
    assert runtime.request_attempts == 1 and not runtime.retries and clock.waits == []


def test_known_certificate_error_is_not_retryable():
    error = httpx.ConnectError("连接失败")
    error.__cause__ = ssl.SSLCertVerificationError("证书失败")
    assert request_failure(error).kind == ErrorKind.NETWORK
    assert not request_failure(error).retryable


def test_overslept_backoff_does_not_count_unsent_retry():
    clock = Clock()
    runtime = Execution(ExecutionSettings(task_timeout=1), clock=clock, sleep=lambda _: clock.sleep(2))
    send = Mock(side_effect=httpx.ConnectTimeout("超时"))
    with execution_scope(runtime), pytest.raises(BudgetExceeded, match="任务时间"):
        request_with_retry("llm", 30, send)
    assert send.call_count == runtime.request_attempts == 1
    assert not runtime.retries


def test_zero_retries_keeps_one_attempt():
    runtime, clock = _execution(max_retries=0)
    send = Mock(side_effect=httpx.ConnectTimeout("超时"))
    with execution_scope(runtime), pytest.raises(httpx.ConnectTimeout):
        request_with_retry("llm", 30, send)
    assert send.call_count == 1 and not clock.waits and not runtime.retries


def test_transient_timeout_then_success_and_backoff_cap(settings, monkeypatch):
    runtime, clock = _execution(retry_base_delay=1, retry_max_delay=1.5)
    send = Mock(side_effect=[httpx.ReadTimeout("超时"), httpx.Response(503), _chat_response("成功")])
    with httpx.Client(transport=httpx.MockTransport(send)) as transport, execution_scope(runtime):
        monkeypatch.setattr(llm_module, "ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=transport))
        result = AgentLoop(llm_module.LLMClient(settings), create_tool_registry(),
                           execution_settings=runtime.settings).run("离线任务")
    assert result.status == "completed" and result.model_rounds == 1
    assert result.model_request_attempts == send.call_count == 3
    assert [event.kind for event in result.retry_events] == [ErrorKind.TIMEOUT, ErrorKind.SERVER]
    assert clock.waits == [1.25, 1.5]


def test_embedding_retries_only_the_failed_batch(monkeypatch):
    settings = EmbeddingSettings(api_key="mock-key", base_url="https://mock.invalid/v1", model="embed",
                                 batch_size=1, timeout=60)
    seen = []

    def handle(request):
        seen.append((json.loads(request.content)["input"], request.extensions["timeout"]["read"]))
        if len(seen) == 2:
            return httpx.Response(502)
        return httpx.Response(200, json={"model": "embed", "object": "list",
                                        "data": [{"index": 0, "embedding": [1.0, 2.0]}]})

    runtime, _ = _execution(task_timeout=10, tool_timeout=3)
    with httpx.Client(transport=httpx.MockTransport(handle)) as transport, execution_scope(runtime), runtime.tool():
        monkeypatch.setattr(embeddings, "OpenAIEmbeddings",
                            lambda **kwargs: OpenAIEmbeddings(**kwargs, http_client=transport))
        assert embeddings.EmbeddingClient(settings).embed_documents(["甲", "乙"]) == [[1, 2], [1, 2]]
    assert seen == [(["甲"], 3), (["乙"], 3), (["乙"], 2.375)]
    assert runtime.request_attempts == 3 and runtime.model_request_attempts == 0
    assert [event.service for event in runtime.retries] == ["embedding"]


def test_rerank_exhaustion_keeps_explicit_fallback():
    runtime, _ = _execution(max_retries=1, tool_timeout=5)
    send = Mock(side_effect=[httpx.Response(503), httpx.Response(503)])
    base = Mock()
    base.search.return_value = [RetrievalResult("a", "正文", 0.1, {"source": "a.md"})]
    with httpx.Client(transport=httpx.MockTransport(send)) as transport, execution_scope(runtime), runtime.tool():
        reranker = CohereReranker(CohereSettings(api_key="mock-key"), transport)
        output = RerankedRetriever(base, ResultControls(enabled=True, on_error="rrf"), reranker).search("模拟")
    assert output.status == "fallback" and output.error_code == "http_status"
    assert output.error_kind == ErrorKind.SERVER and output.error_status_code == 503
    assert output.results[0].hit.chunk_id == "a"
    assert send.call_count == 2 and runtime.retries[0].service == "rerank"
    assert [call.args[0].extensions["timeout"]["read"] for call in send.call_args_list] == [5, 4.375]


def test_model_corrects_parameters_without_replaying_bad_tool_call():
    llm = Mock()
    llm.invoke.side_effect = [
        _calls(("read_voltage", "bad", {"device_id": 1})),
        _calls(("read_voltage", "corrected", {"device_id": "SIM-001"})),
        AIMessage(content="已获得电压"),
    ]
    result = AgentLoop(llm, create_tool_registry(), execution_settings=ExecutionSettings()).run("查电压")
    replies = [message for message in result.messages if isinstance(message, ToolMessage)]
    assert result.status == "completed" and result.tool_calls == 2 and result.retry_attempts == 0
    assert [message.tool_call_id for message in replies] == ["bad", "corrected"]
    assert json.loads(replies[0].content)["kind"] == ErrorKind.INVALID_ARGUMENTS


def test_parameter_correction_budget_closes_batch():
    llm = Mock()
    llm.invoke.return_value = _calls(("read_voltage", "bad", {"device_id": 1}),
                                    ("read_temperature", "skip", {"device_id": "SIM-001"}))
    result = AgentLoop(llm, create_tool_registry(), execution_settings=ExecutionSettings(max_tool_corrections=0)).run("查数据")
    assert result.status == "limit_reached" and result.error_code == "max_tool_corrections"
    assert [item.error_code for item in result.trace] == ["invalid_arguments", "max_tool_corrections"]
    llm.invoke.assert_called_once()


def test_repeated_calls_ignore_object_key_order_and_close_pending_requests():
    registry = create_tool_registry()
    registry.remove("search_knowledge")

    def search_knowledge(query: str, mode: str) -> dict:
        """仅返回模拟证据。"""
        return {"status": "empty", "results": []}

    registry.register(StructuredTool.from_function(search_knowledge))
    llm = Mock()
    llm.invoke.side_effect = [
        _calls(("search_knowledge", "first", {"query": "STM32", "mode": "hybrid"})),
        _calls(("search_knowledge", "repeat", {"mode": "hybrid", "query": "STM32"}),
               ("read_voltage", "skip", {"device_id": "SIM-001"})),
    ]
    result = AgentLoop(llm, registry, execution_settings=ExecutionSettings(max_repeat_calls=1)).run("查资料")
    assert result.status == "limit_reached" and result.error_code == "repeated_tool_call"
    assert result.tool_calls == 1 and [item.status for item in result.trace] == ["ok", "skipped", "skipped"]
    assert [msg.tool_call_id for msg in result.messages if isinstance(msg, ToolMessage)] == ["first", "repeat", "skip"]


@pytest.mark.parametrize(("task_time", "tool_time", "code"), [(2, 8, "task_timeout"), (8, 2, "tool_timeout")])
def test_late_sync_tool_result_is_preserved_and_rest_of_batch_skipped(task_time, tool_time, code):
    runtime, clock = _execution(task_timeout=task_time, tool_timeout=tool_time)
    registry = create_tool_registry()
    old = registry.remove("read_voltage")

    def read_voltage(device_id: str) -> dict:
        """模拟一次无法提前终止的同步读数。"""
        value = old.invoke({"device_id": device_id})
        clock.now += 3
        return value

    registry.register(StructuredTool.from_function(read_voltage))
    llm = Mock()
    llm.invoke.return_value = _calls(("read_voltage", "late", {"device_id": "SIM-002"}),
                                    ("read_temperature", "skip", {"device_id": "SIM-002"}))
    with execution_scope(runtime):
        result = AgentLoop(llm, registry, execution_settings=runtime.settings).run("查设备")
        report = DiagnosisReporter(llm).generate(result)
    assert result.status == report.status == "limit_reached" and result.error_code == report.error_code == code
    assert result.tool_calls == 1 and [item.status for item in result.trace] == ["ok", "skipped"]
    assert report.devices[0].voltage_v == 2.8 and report.devices[0].temperature_c is None
    assert result.elapsed_seconds == 3 and report.analysis is None
    llm.invoke.assert_called_once()
    llm.invoke_structured.assert_not_called()


def test_late_model_tool_batch_is_acknowledged_without_execution():
    runtime, clock = _execution(task_timeout=2)
    llm = Mock()

    def respond(*args, **kwargs):
        clock.now = 3
        return _calls(("read_voltage", "late", {"device_id": "SIM-001"}))

    llm.invoke.side_effect = respond
    with execution_scope(runtime):
        result = AgentLoop(llm, create_tool_registry(), execution_settings=runtime.settings).run("查设备")
    assert result.error_code == "task_timeout" and result.tool_calls == 0
    assert result.messages[-1].tool_call_id == "late" and result.messages[-1].status == "error"


def test_report_uses_remaining_agent_budget():
    runtime, clock = _execution(task_timeout=2)
    llm = Mock()
    llm.invoke.side_effect = [
        _calls(("read_voltage", "volts", {"device_id": "SIM-002"})), AIMessage(content="读数可用"),
    ]
    with execution_scope(runtime):
        result = AgentLoop(llm, create_tool_registry(), execution_settings=runtime.settings).run("检查")
        clock.now = 2
        report = DiagnosisReporter(llm).generate(result)
    assert report.agent_status == result.status == "completed" and report.status == "limit_reached"
    assert report.error_code == "task_timeout" and report.devices[0].voltage_v == 2.8
    assert runtime.report_model_calls == 0
    llm.invoke_structured.assert_not_called()


def test_tool_permission_is_terminal_and_batch_is_closed():
    registry = create_tool_registry()
    registry.remove("search_knowledge")

    def search_knowledge(query: str) -> dict:
        """模拟工具依赖收到 HTTP 403。"""
        raise embeddings.EmbeddingError("敏感底层上下文", code="authentication", kind=ErrorKind.PERMISSION,
                                        status_code=403, original_type="PermissionDeniedError")

    registry.register(StructuredTool.from_function(search_knowledge))
    llm = Mock()
    llm.invoke.return_value = _calls(("search_knowledge", "kb", {"query": "STM32"}),
                                    ("read_voltage", "skip", {"device_id": "SIM-001"}))
    result = AgentLoop(llm, registry).run("查资料")
    assert result.status == "failed" and result.error_kind == ErrorKind.PERMISSION
    assert [item.status for item in result.trace] == ["error", "skipped"]
    body = json.loads(result.messages[-2].content)
    assert body["http_status"] == 403 and body["original_type"] == "PermissionDeniedError"
    assert "敏感" not in result.messages[-2].content
    llm.invoke.assert_called_once()


def test_structured_http_timeout_is_clamped_and_schema_failure_is_not_retried(settings, monkeypatch):
    runtime, _ = _execution(task_timeout=2)
    send = Mock(return_value=_chat_response("{}"))
    with httpx.Client(transport=httpx.MockTransport(send)) as transport, execution_scope(runtime):
        monkeypatch.setattr(llm_module, "ChatOpenAI", lambda **kwargs: ChatOpenAI(**kwargs, http_client=transport))
        with pytest.raises(LLMError, match="校验失败") as error:
            llm_module.LLMClient(settings).invoke_structured([HumanMessage(content="JSON")], DiagnosisAnalysis)
    assert error.value.kind == ErrorKind.STRUCTURED_OUTPUT
    assert send.call_count == runtime.model_request_attempts == 1
    assert send.call_args.args[0].extensions["timeout"]["read"] == 2
