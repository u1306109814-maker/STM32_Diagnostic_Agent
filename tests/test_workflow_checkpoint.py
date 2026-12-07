"""离线验证线程隔离、单轮重置、原生查询与跨进程 SQLite 保存。"""

import json
import sqlite3
import subprocess
import sys
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import ErrorKind, LLMError
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError, open_checkpointer


def _config(name="demo-a"):
    """构造指定线程的运行配置。"""
    return {"configurable": {"thread_id": name}}


def _model(*replies):
    """注入按次返回固定消息或错误的客户端。"""
    model = Mock()
    model.invoke.side_effect = replies
    return model


def _answer(text):
    """构造具有已知用量的离线模型回复。"""
    return AIMessage(
        content=text, usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3},
    )


def _tool_request(call_id):
    """构造绑定到唯一工具调用 ID 的知识检索请求。"""
    return AIMessage(content="", tool_calls=[
        {"id": call_id, "name": "search_knowledge", "args": {"query": "模拟复位"}},
    ])


def _registry():
    """提供返回模拟证据的只读工具及执行记录。"""
    calls = []

    @tool
    def search_knowledge(query: str) -> dict:
        """读取离线模拟知识片段。"""
        calls.append(query)
        return {"status": "ok", "results": [{"hit": {
            "chunk_id": "mock-unique-chunk", "text": "仅用于模拟的原始内容。",
            "metadata": {"source": "simulated_reset.md", "page": 1, "simulated": True},
        }}]}

    tools = ToolRegistry()
    tools.register(search_knowledge)
    return tools, calls


def _questions(messages):
    """只提取用户消息，用于比较线程间可见历史。"""
    return [message.content for message in messages if isinstance(message, HumanMessage)]


def test_none_keeps_independent_invocations():
    client = _model(_answer("甲"), _answer("乙"))
    graph = build_agent_workflow(client, ToolRegistry())
    graph.invoke({"query": "第一问"})
    second = graph.invoke({"query": "第二问"})
    assert _questions(second["messages"]) == ["第二问"]
    with pytest.raises(CheckpointError, match="checkpoint_disabled"):
        graph.invoke({"query": "额外问题"}, _config())
    assert client.invoke.call_count == 2


def test_memory_turns_keep_messages_and_reset_runtime(tmp_path):
    client = _model(_tool_request("kb-1"), _answer("第一轮完成"), _answer("第二轮完成"),
                    _tool_request("kb-3"), _answer("第三轮完成"))
    tools, calls = _registry()
    with open_checkpointer("memory") as saver:
        assert isinstance(saver, InMemorySaver)
        graph = build_agent_workflow(client, tools, checkpointer=saver, max_rounds=2, max_tool_calls=1)
        first = graph.invoke({"query": "第一问"}, _config(), trace_local=True, trace_directory=tmp_path)
        progress = []
        second = graph.invoke({"query": "第二问"}, _config(), trace_local=True, trace_directory=tmp_path,
                              progress=progress.append)
        third = graph.invoke({"query": "第三问"}, _config())
        snapshot = graph.get_state(_config())
    assert first["model_call_count"] == 2 and first["tool_call_count"] == 1
    assert second["model_call_count"] == 1 and second["tool_call_count"] == 0
    assert third["model_call_count"] == 2 and third["tool_call_count"] == 1
    assert first["sources"][0].chunk_id == "mock-unique-chunk"
    assert second["sources"] == [] and third["sources"][0].chunk_id == "mock-unique-chunk"
    assert second["tool_trace"] == [] and len(third["tool_trace"]) == 1
    assert second["visited_nodes"] == ["validate_input", "call_model", "finalize"]
    assert third["visited_nodes"] == ["validate_input", "call_model", "tools", "call_model", "finalize"]
    assert second["token_usage"]["total_tokens"] == 3
    assert first["token_usage"]["known_attempts"] == 1 and first["token_usage"]["unknown_attempts"] == 1
    assert first["trace_id"] != second["trace_id"] != third["trace_id"]
    rows = [json.loads((tmp_path / f'{item["trace_id"]}.jsonl').read_text(encoding="utf-8").splitlines()[0])
            for item in (first, second)]
    assert rows[0]["metadata"]["thread_ref"] == rows[1]["metadata"]["thread_ref"] != "demo-a"
    assert _questions(second["messages"]) == ["第一问", "第二问"]
    assert sum(isinstance(message, SystemMessage) for message in third["messages"]) == 1
    assert [message.tool_call_id for message in third["messages"] if isinstance(message, ToolMessage)] == ["kb-1", "kb-3"]
    assert snapshot.values["messages"][-1].content == "第三轮完成" and not snapshot.next
    assert calls == ["模拟复位", "模拟复位"] and client.invoke.call_count == 5 and progress


def test_new_memory_thread_has_no_other_history():
    client = _model(_answer("回答甲"), _answer("回答乙"))
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, ToolRegistry(), checkpointer=saver)
        assert not graph.get_state(_config("demo-b")).values
        graph.invoke({"query": "问题甲"}, _config())
        second = graph.invoke({"query": "问题乙"}, _config("demo-b"))
        history = list(graph.get_state_history(_config()))
    assert _questions(second["messages"]) == ["问题乙"] and second["result"] == "回答乙"
    assert _questions(history[0].values["messages"]) == ["问题甲"]
    assert history[0].values["result"] == "回答甲"
    assert history[0].created_at and history[0].config["configurable"]["checkpoint_id"]


def test_error_and_retry_fields_are_per_turn():
    transient = LLMError("private payload", code="timeout", kind=ErrorKind.TIMEOUT, retryable=True, status_code=504)
    client = _model(transient, transient, _answer("新一轮正常"))
    execution = ExecutionSettings(retry_base_delay=0, retry_max_delay=0)
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, ToolRegistry(), checkpointer=saver, max_attempts=2,
                                     execution_settings=execution)
        first = graph.invoke({"query": "超时任务"}, _config())
        second = graph.invoke({"query": "恢复后新问题"}, _config())
        entry = next(item for item in graph.get_state_history(_config()) if item.next == ("call_model",))
    assert first["retry_count"] == 1 and first["status"] == "failed"
    assert first["exit_reason"] == "retry_exhausted" and first["http_status"] == 504
    assert second["retry_count"] == 0 and second["status"] == "completed"
    assert second["exit_reason"] == "completed" and second["result"] == "新一轮正常"
    assert second["error_kind"] is None and second["http_status"] is None
    assert entry.values["result"] is None and entry.values["status"] == "running"
    assert entry.values["exit_reason"] is None and entry.values["model_call_count"] == 0


def test_finalized_budget_turn_has_closed_tool_protocol():
    client = _model(_tool_request("closed-id"), _answer("第二轮成功"))
    tools, calls = _registry()
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, max_tool_calls=0)
        first = graph.invoke({"query": "无工具配额"}, _config())
        second = graph.invoke({"query": "第二问"}, _config())
    assert first["status"] == "budget_exhausted" and first["messages"][-1].tool_call_id == "closed-id"
    assert first["messages"][-1].status == "error"
    assert second["status"] == "completed" and second["tool_trace"] == [] and calls == []


def test_time_budget_starts_again_on_following_turn():
    now = [10.0]
    client = Mock()

    def answer(*_args, **_kwargs):
        if client.invoke.call_count == 1:
            now[0] += 2
        return _answer("模拟回答")

    client.invoke.side_effect = answer
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, ToolRegistry(), checkpointer=saver, clock=lambda: now[0],
                                     execution_settings=ExecutionSettings(task_timeout=1))
        first = graph.invoke({"query": "耗时测试"}, _config())
        now[0] += 10
        second = graph.invoke({"query": "新一轮"}, _config())
    assert first["status"] == "timed_out" and first["exit_reason"] == "task_timeout"
    assert second["status"] == "completed" and second["elapsed_seconds"] == 0
    assert _questions(second["messages"]) == ["耗时测试", "新一轮"]


def test_pending_workflow_and_unpaired_messages_both_reject_new_turn():
    client = _model(_tool_request("pending-id"))
    tools, _ = _registry()
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver)
        # 在测试中构造实际有待执行节点的快照，验证新问题不会被追加。
        graph.graph.update_state(
            _config(), {"messages": [SystemMessage(content="模拟规则"), HumanMessage(content="模拟中断")],
                        "status": "running"}, as_node="validate_input",
        )
        snapshot = graph.get_state(_config())
        assert snapshot.next == ("call_model",)
        with pytest.raises(CheckpointError, match="checkpoint_incomplete"):
            graph.invoke({"query": "不可追加"}, _config())
        assert graph.get_state(_config()).config == snapshot.config

        # 即使状态被写成终态，也不能跳过消息协议检查。
        graph.graph.update_state(
            _config(), {"messages": [_tool_request("unpaired")], "status": "failed"}, as_node="finalize",
        )
        assert not graph.get_state(_config()).next
        with pytest.raises(CheckpointError, match="checkpoint_incomplete"):
            graph.invoke({"query": "仍不可追加"}, _config())
        assert _questions(graph.get_state(_config()).values["messages"]) == ["模拟中断"]
    client.invoke.assert_not_called()


@pytest.mark.parametrize("name", ["", " ", "../demo", "中文", "a" * 65, None])
def test_invalid_thread_ids(name):
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(None, ToolRegistry(), checkpointer=saver)
        with pytest.raises(CheckpointError, match="invalid_thread_id"):
            graph.get_state(_config(name))


def test_explicit_checkpoint_id_and_namespace_are_rejected():
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(None, ToolRegistry(), checkpointer=saver)
        for field in ("checkpoint_id", "checkpoint_ns"):
            config = _config()
            config["configurable"][field] = "historical"
            with pytest.raises(CheckpointError, match="invalid_checkpoint_config"):
                graph.get_state(config)


def test_sqlite_reopens_and_reconstructs_tool_results(tmp_path):
    path = tmp_path / "reopen.sqlite3"
    model = _model(_tool_request("sqlite-call"), _answer("第一答"), _answer("第二答"))
    tools, calls = _registry()
    with open_checkpointer("sqlite", path) as saver:
        assert isinstance(saver, SqliteSaver) and not saver.serde.pickle_fallback
        connection = saver.conn
        graph = build_agent_workflow(model, tools, checkpointer=saver)
        graph.invoke({"query": "SQLite 第一问"}, _config(), progress=lambda _event: None)
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        connection.execute("SELECT 1")
    assert path.is_file()
    with open_checkpointer("sqlite", path, create=False) as saver:
        graph = build_agent_workflow(model, tools, checkpointer=saver)
        current = graph.get_state(_config())
        assert current.values["sources"][0].chunk_id == "mock-unique-chunk"
        assert current.values["tool_trace"][0].call_id == "sqlite-call"
        assert not graph.get_state(_config("other")).values
        assert len(list(graph.get_state_history(_config()))) > 1 and model.invoke.call_count == 2
        graph.invoke({"query": "SQLite 第二问"}, _config())
        assert _questions(graph.get_state(_config()).values["messages"]) == ["SQLite 第一问", "SQLite 第二问"]
    assert calls == ["模拟复位"]


def test_sqlite_offline_across_processes(tmp_path):
    script = """
import sys
from langchain_core.messages import AIMessage, HumanMessage
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.checkpoint import open_checkpointer

class Fake:
    def invoke(self, messages, *, tools):
        return AIMessage(content=str(sum(isinstance(item, HumanMessage) for item in messages)))

with open_checkpointer("sqlite", sys.argv[1]) as saver:
    graph = build_agent_workflow(Fake(), ToolRegistry(), checkpointer=saver)
    result = graph.invoke({"query": sys.argv[3]}, {"configurable": {"thread_id": sys.argv[2]}})
    print(result["result"])
"""
    database = str(tmp_path / "process.sqlite3")
    for thread, question, count in (("demo-a", "a1", "1"), ("demo-a", "a2", "2"), ("demo-b", "b1", "1")):
        result = subprocess.run([sys.executable, "-c", script, database, thread, question],
                                check=True, capture_output=True, text=True, timeout=40)
        assert result.stdout.strip() == count
    result = subprocess.run([
        sys.executable, "-m", "stm32_diagnostic_agent.workflow", "--agent", "--checkpointer", "sqlite",
        "--checkpoint-db", database, "--thread-id", "demo-a", "--show-state",
    ], check=True, capture_output=True, text=True, timeout=40)
    status = json.loads(result.stdout)
    assert status["message_count"] == 5 and status["thread_id"] == "demo-a"
    assert status["status"] == "completed" and status["checkpoint_id"] and status["next_nodes"] == []


def test_cli_query_uses_no_credentials_and_omits_raw_payload(tmp_path, monkeypatch, capsys):
    secret = "offline-config-marker"
    monkeypatch.setenv("LLM_API_KEY", secret)
    load = Mock(side_effect=AssertionError("状态查询不读取模型配置"))
    monkeypatch.setattr(cli, "load_settings", load)
    path = tmp_path / "show.sqlite3"
    words = "private-user-question"
    with open_checkpointer("sqlite", path) as saver:
        graph = build_agent_workflow(_model(_answer("private-model-response")), ToolRegistry(), checkpointer=saver)
        graph.invoke({"query": words}, _config())
    assert secret.encode() not in path.read_bytes()
    for action in ("--show-state", "--show-history"):
        assert cli.main(["--agent", "--checkpointer", "sqlite", "--checkpoint-db", str(path),
                         "--thread-id", "demo-a", action]) == 0
        display = capsys.readouterr().out
        assert all(value not in display for value in (words, secret, "private-model-response"))
        if action == "--show-history":
            assert json.loads(display)["returned_count"] > 1
    load.assert_not_called()


def test_cli_memory_multiple_questions_reuse_one_graph(monkeypatch, capsys):
    client = _model(_answer("一"), _answer("二"))
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "LLMClient", lambda _settings: client)
    assert cli.main(["第一问", "--agent", "--checkpointer", "memory", "--thread-id", "demo-a",
                     "--next-query", "第二问"]) == 0
    display = json.loads(capsys.readouterr().out)
    assert display["thread_id"] == "demo-a" and [row["result"] for row in display["turns"]] == ["一", "二"]
    assert _questions(client.invoke.call_args.args[0]) == ["第一问", "第二问"]


def test_invalid_or_missing_sqlite_database_does_not_create_file(tmp_path):
    with pytest.raises(CheckpointError, match="invalid_checkpoint_db"):
        with open_checkpointer("sqlite", tmp_path / "not-sqlite.txt"):
            pytest.fail("拒绝无效路径")
    path = tmp_path / "missing.sqlite3"
    with pytest.raises(CheckpointError, match="checkpoint_db_missing"):
        with open_checkpointer("sqlite", path, create=False):
            pytest.fail("查询不创建数据库")
    assert not path.exists()
    with pytest.raises(CheckpointError, match="invalid_checkpoint_config"):
        with open_checkpointer("memory", path):
            pytest.fail("内存模式不接受文件")
