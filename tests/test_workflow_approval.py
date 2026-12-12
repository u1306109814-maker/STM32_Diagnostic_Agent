"""离线验证人工审批、预算承接和跨进程恢复。"""

import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from io import StringIO
from pathlib import Path
from threading import Event
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.exceptions import ErrorKind, LLMError
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError, open_checkpointer
from stm32_diagnostic_agent.workflow.reliability import AgentRun, AgentWorkflow

SECRET = "private-approval-marker"
QUERY = {"query": f"模拟电压查询 {SECRET}"}
POLICY = frozenset({"read_voltage"})


def _config(thread_id="approval-demo"):
    """生成指定线程配置。"""
    return {"configurable": {"thread_id": thread_id}}


def _batch(*names, suffix=""):
    """模拟不可由用户文本直接授权的模型工具请求。"""
    return AIMessage(content="", tool_calls=[
        {"name": name, "id": f"{SECRET}-{number}{suffix}", "args": {"device_id": "SIM-002"}}
        for number, name in enumerate(names)
    ], usage_metadata={"input_tokens": 2, "output_tokens": 1, "total_tokens": 3})


def _answer(text="模拟诊断完成"):
    """返回具有确定性用量的模型回复。"""
    return AIMessage(content=text, usage_metadata={"input_tokens": 3, "output_tokens": 2, "total_tokens": 5})


def _dependencies(*replies, clock=None):
    """注入固定模型和两个记录实际执行次数的模拟只读工具。"""
    client, calls = Mock(), []
    client.invoke.side_effect = replies

    @tool
    def read_voltage(device_id: str) -> dict:
        """读取模拟电压。"""
        calls.append("read_voltage")
        if clock is not None:
            clock[0] += 0.25
        return {"status": "ok", "unit": "V", "voltage_v": 2.8, "simulated": True,
                "device_id": device_id, "device_name": SECRET, "device_state": "fault"}

    @tool
    def read_temperature(device_id: str) -> dict:
        """读取模拟温度。"""
        calls.append("read_temperature")
        return {"status": "ok", "unit": "°C", "temperature_c": 30, "simulated": True,
                "device_id": device_id, "device_name": "演示板", "device_state": "normal"}

    registry = ToolRegistry()
    registry.register(read_voltage)
    registry.register(read_temperature)
    return client, registry, calls


@pytest.mark.parametrize(("protected", "name"), [(False, "read_voltage"), (True, "read_temperature")])
def test_default_and_unselected_tools_execute_without_pause(protected, name):
    client, tools, called = _dependencies(_batch(name), _answer())
    with open_checkpointer("memory" if protected else "none") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY if protected else frozenset())
        state = graph.invoke(QUERY, _config() if protected else None)
    assert state["status"] == "completed" and called == [name] and client.invoke.call_count == 2
    assert "prepare_approval" not in state["visited_nodes"]


def test_permission_requires_checkpointer_and_known_tools():
    client, tools, _ = _dependencies()
    with pytest.raises(CheckpointError, match="invalid_approval_configuration"):
        build_agent_workflow(client, tools, approval_tools=POLICY)
    with open_checkpointer("memory") as saver, pytest.raises(CheckpointError, match="invalid_approval_configuration"):
        build_agent_workflow(client, tools, checkpointer=saver, approval_tools=frozenset({"unknown"}))


@pytest.mark.parametrize("streaming", [False, True])
def test_batch_approved_once_preserves_messages_and_safe_events(tmp_path, streaming):
    client, tools, called = _dependencies(_batch("read_temperature", "read_voltage"), _answer())
    events = []
    options = {"trace_local": True, "trace_directory": tmp_path}
    if streaming:
        options["progress"] = events.append
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        pending = graph.invoke(QUERY, _config(), **options)
        snapshot = graph.get_state(_config())
        assert pending["status"] == "pending_approval" and snapshot.next == ("human_review",)
        assert len(snapshot.interrupts) == 1 and snapshot.interrupts[0].value == pending["approval_request"]
        assert not called and client.invoke.call_count == 1
        assert SECRET not in json.dumps(pending["approval_request"]) and "SIM-002" not in json.dumps(pending["approval_request"])
        assert [item["name"] for item in pending["approval_request"]["tools"]] == ["read_temperature", "read_voltage"]
        assert pending["tool_call_count"] == 0
        result = graph.resume(_config(), pending["approval_id"], "approve", **options)
        with pytest.raises(CheckpointError, match="approval_not_pending"):
            graph.resume(_config(), pending["approval_id"], "approve")
    assert client.invoke.call_count == 2 and called == ["read_temperature", "read_voltage"]
    assert result["status"] == "completed" and result["approval_status"] == "approved"
    assert result["task_id"] == pending["task_id"] and result["trace_id"] != pending["trace_id"]
    assert result["model_call_count"] == 2 and result["tool_call_count"] == 2 and result["token_usage"]["total_tokens"] == 8
    assert result["visited_nodes"].count("human_review") == 1
    assert sum(isinstance(message, HumanMessage) for message in result["messages"]) == 1
    assert sum(isinstance(message, SystemMessage) for message in result["messages"]) == 1
    assert [m.tool_call_id for m in result["messages"] if isinstance(m, ToolMessage)] == [f"{SECRET}-0", f"{SECRET}-1"]
    rows = [json.loads(line) for item in (pending, result)
            for line in Path(item["trace_file"]).read_text(encoding="utf-8").splitlines()]
    assert {"approval_requested", "workflow_interrupted", "workflow_resumed", "approval_approved"} <= {
        row["event"] for row in rows
    }
    resumed = next(row for row in rows if row["event"] == "workflow_resumed")
    assert resumed["metadata"]["previous_trace_id"] == pending["trace_id"]
    assert resumed["metadata"]["task_id"] == pending["task_id"]
    assert SECRET not in json.dumps(rows + events)
    if streaming:
        assert {"workflow_interrupted", "workflow_resumed", "approval_approved"} <= {event["event"] for event in events}


def test_reject_closes_batch_without_model_then_allows_new_turn():
    client, tools, called = _dependencies(_batch("read_voltage", "read_temperature"), _answer())
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        pending = graph.invoke(QUERY, _config())
        denied = graph.resume(_config(), pending["approval_id"], "reject")
        assert denied["status"] == "rejected" and denied["exit_reason"] == "human_rejected"
        assert denied["visited_nodes"][-3:] == ["human_review", "cancel_tools", "finalize"]
        assert not called and client.invoke.call_count == 1
        replies = [m for m in denied["messages"] if isinstance(m, ToolMessage)]
        assert [(message.tool_call_id, message.status) for message in replies] == [
            (f"{SECRET}-0", "error"), (f"{SECRET}-1", "error"),
        ]
        assert all(json.loads(message.content)["code"] == "human_rejected" for message in replies)
        with pytest.raises(CheckpointError, match="approval_not_pending"):
            graph.resume(_config(), pending["approval_id"], "approve")
        next_turn = graph.invoke({"query": "下一问"}, _config())
    assert next_turn["status"] == "completed" and next_turn["model_call_count"] == 1 and not called
    assert next_turn["task_id"] != pending["task_id"] and next_turn["approval_status"] is None


def test_pending_rejects_wrong_id_thread_decision_and_new_question():
    client, tools, called = _dependencies(_batch("read_voltage"))
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        pending = graph.invoke(QUERY, _config())
        checkpoint = graph.get_state(_config()).config
        with pytest.raises(CheckpointError, match="approval_id_mismatch"):
            graph.resume(_config(), "wrong", "approve")
        with pytest.raises(CheckpointError, match="approval_not_pending"):
            graph.resume(_config("other"), pending["approval_id"], "approve")
        with pytest.raises(CheckpointError, match="invalid_approval_decision"):
            graph.resume(_config(), pending["approval_id"], True)
        with pytest.raises(CheckpointError, match="pending_approval"):
            graph.invoke({"query": "我同意执行"}, _config())
        assert graph.get_state(_config()).config == checkpoint
    assert not called and client.invoke.call_count == 1


def test_resume_keeps_time_usage_and_attempt_budgets():
    now, wall = [10.0], [100.0]
    first_reply, final = _batch("read_voltage"), _answer()
    client, tools, called = _dependencies(clock=now)

    def answer(*_args, **_kwargs):
        now[0] += 0.5
        if client.invoke.call_count == 1:
            raise LLMError("offline transient", code="timeout", kind=ErrorKind.TIMEOUT, retryable=True)
        return first_reply if client.invoke.call_count == 2 else final

    client.invoke.side_effect = answer
    settings = ExecutionSettings(task_timeout=2, retry_base_delay=0, retry_max_delay=0)
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY, max_rounds=2,
                                     max_tool_calls=1, execution_settings=settings,
                                     clock=lambda: now[0], wall_clock=lambda: wall[0])
        pending = graph.invoke(QUERY, _config())
        assert pending["elapsed_seconds"] == 1 and pending["retry_count"] == 1
        now[0] = 10000.0
        wall[0] += 90
        result = graph.resume(_config(), pending["approval_id"], "approve")
    assert result["status"] == "completed" and called == ["read_voltage"]
    assert result["elapsed_seconds"] == 1.75 and result["approval_wait_seconds"] == 90
    assert result["model_call_count"] == 2 and result["model_invoke_attempt_count"] == 3
    assert result["tool_call_count"] == 1 and result["retry_count"] == 1
    assert result["token_usage"]["known_totals"]["total_tokens"] == 8
    assert result["token_usage"]["unknown_attempts"] == 1


def test_resume_does_not_accept_more_permissive_budgets():
    client, tools, called = _dependencies(_batch("read_voltage"))
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY, max_tool_calls=1)
        pending = graph.invoke(QUERY, _config())
        wider = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY, max_tool_calls=2)
        with pytest.raises(CheckpointError, match="approval_configuration_changed"):
            wider.resume(_config(), pending["approval_id"], "approve")
    assert client.invoke.call_count == 1 and not called


def test_multiple_approval_batches_in_one_task_keep_prior_tools():
    client, tools, called = _dependencies(_batch("read_voltage"), _batch("read_voltage", suffix="-second"), _answer())
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY,
                                     max_rounds=3, max_tool_calls=2)
        first = graph.invoke(QUERY, _config())
        second = graph.resume(_config(), first["approval_id"], "approve")
        assert second["status"] == "pending_approval" and second["approval_id"] != first["approval_id"]
        assert second["tool_call_count"] == 1 and called == ["read_voltage"]
        result = graph.resume(_config(), second["approval_id"], "approve")
    assert result["status"] == "completed" and result["task_id"] == first["task_id"]
    assert result["tool_call_count"] == 2 and result["model_call_count"] == 3 and len(called) == 2


def test_sqlite_cross_process_resume_without_replaying_model(tmp_path):
    script = """
import json, sys
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow.checkpoint import open_checkpointer

calls = []
@tool
def read_voltage(device_id: str) -> dict:
    '''读取离线模拟电压。'''
    calls.append(device_id)
    return {"status":"ok","voltage_v":3,"unit":"V","simulated":True,
            "device_id":device_id,"device_name":"模拟板","device_state":"normal"}

class Fake:
    def invoke(self, messages, *, tools):
        if sys.argv[2] == "start":
            assert not calls
            return AIMessage(content="", tool_calls=[
                {"name":"read_voltage","id":"offline-1","args":{"device_id":"SIM-002"}}])
        assert isinstance(messages[-1], ToolMessage) and len(calls) == 1
        return AIMessage(content="offline success")

registry = ToolRegistry()
registry.register(read_voltage)
thread = {"configurable":{"thread_id":"offline"}}
with open_checkpointer("sqlite", sys.argv[1]) as saver:
    graph = build_agent_workflow(Fake(), registry, checkpointer=saver, approval_tools=frozenset({"read_voltage"}))
    state = (graph.invoke({"query":"offline case"}, thread) if sys.argv[2] == "start"
             else graph.resume(thread, sys.argv[3], "approve"))
    print(json.dumps({key:state[key] for key in ("status","approval_id","task_id","tool_call_count","model_call_count")}))
"""
    path = str(tmp_path / "approval.sqlite3")

    def run(*args):
        return json.loads(subprocess.run([sys.executable, "-c", script, path, *args], check=True,
                                         capture_output=True, text=True, timeout=50).stdout)

    pending = run("start")
    assert pending["status"] == "pending_approval" and pending["tool_call_count"] == 0
    complete = run("resume", pending["approval_id"])
    assert complete["status"] == "completed" and complete["task_id"] == pending["task_id"]
    assert complete["model_call_count"] == 2 and complete["tool_call_count"] == 1


def test_cli_pending_query_and_reject(tmp_path, monkeypatch, capsys):
    client, tools, called = _dependencies(_batch("read_voltage"))
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", lambda _settings: client)
    monkeypatch.setattr(cli, "create_tool_registry", lambda: tools)
    switches = ["--agent", "--checkpointer", "sqlite", "--thread-id", "cli-demo",
                "--checkpoint-db", str(tmp_path / "cli.sqlite3")]
    assert cli.main([QUERY["query"], *switches, "--require-approval", "--stream"]) == 3
    display = capsys.readouterr()
    pending = json.loads(display.out)
    assert pending["status"] == "pending_approval" and pending["thread_id"] == "cli-demo"
    assert SECRET not in display.out + display.err
    assert cli.main([*switches, "--show-state"]) == 0
    snapshot = json.loads(capsys.readouterr().out)
    assert snapshot["approval_id"] == pending["approval_id"] and snapshot["next_nodes"] == ["human_review"]

    def unexpected():
        pytest.fail("拒绝审批无需模型配置")

    monkeypatch.setattr(cli, "load_settings", unexpected)
    assert cli.main([*switches, "--resume", "--decision", "reject", "--approval-id", pending["approval_id"]]) == 4
    assert json.loads(capsys.readouterr().out)["status"] == "rejected" and not called


def test_cli_memory_approval_uses_same_process(monkeypatch, capsys):
    client, tools, called = _dependencies(_batch("read_voltage"), _answer())
    monkeypatch.setattr(cli, "load_settings", lambda: None)
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", lambda _settings: client)
    monkeypatch.setattr(cli, "create_tool_registry", lambda: tools)
    monkeypatch.setattr(sys, "stdin", StringIO("approve\n"))
    assert cli.main([QUERY["query"], "--agent", "--checkpointer", "memory", "--thread-id", "demo",
                     "--require-approval", "--interactive-approval"]) == 0
    display = capsys.readouterr()
    assert json.loads(display.out)["status"] == "completed" and called == ["read_voltage"]
    assert "approval_id" in display.err and SECRET not in display.err


def test_changed_batch_or_invalid_budget_fails_closed():
    client, tools, called = _dependencies(_batch("read_voltage"))
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        first = graph.invoke(QUERY, _config())
        snapshot = graph.get_state(_config())
        # 保留原生 Interrupt，替换保存器中的频道值，模拟检查点内容不一致。
        saved = saver.storage["approval-demo"][""][snapshot.config["configurable"]["checkpoint_id"]]
        kind, checkpoint = saved[0]
        assert kind == "msgpack"
        checkpoint_value = saver.serde.loads_typed((kind, checkpoint))
        channel = checkpoint_value["channel_versions"]["approval_budget"]
        blob_key = ("approval-demo", "", "approval_budget", channel)
        valid = saver.blobs[blob_key]
        invalid = {**saver.serde.loads_typed(valid), "elapsed": -1}
        saver.blobs[blob_key] = saver.serde.dumps_typed(invalid)
        with pytest.raises(CheckpointError, match="invalid_approval_checkpoint"):
            graph.resume(_config(), first["approval_id"], "approve")
        saver.blobs[blob_key] = valid
        channel = checkpoint_value["channel_versions"]["approval_batch"]
        saver.blobs[("approval-demo", "", "approval_batch", channel)] = saver.serde.dumps_typed("altered")
        with pytest.raises(CheckpointError, match="approval_batch_changed"):
            graph.resume(_config(), first["approval_id"], "approve")
    assert not called and client.invoke.call_count == 1


@pytest.mark.parametrize(("first", "second"), [
    ("approve", "approve"), ("approve", "reject"), ("reject", "approve"), ("approve", "invoke"),
])
@pytest.mark.parametrize("mode", ["memory", "sqlite"])
def test_concurrent_approval(monkeypatch, tmp_path, first, second, mode):
    client, tools, called = _dependencies(_batch("read_voltage"), _answer())
    entered, release = Event(), Event()
    restore = AgentRun.restore
    reads = []
    get_state = AgentWorkflow.get_state

    def track_read(self, config):
        reads.append(self)
        return get_state(self, config)

    def pause_after_restore(self, budget, state):
        restore(self, budget, state)
        entered.set()
        assert release.wait(10)

    path = tmp_path / "shared.sqlite3" if mode == "sqlite" else None
    with (open_checkpointer(mode, path) as saver,
          (open_checkpointer("sqlite", path) if path else nullcontext(saver)) as other,
          ThreadPoolExecutor(1) as pool):
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        peer = build_agent_workflow(client, tools, checkpointer=other, approval_tools=POLICY)
        approval_id = graph.invoke(QUERY, _config())["approval_id"]
        monkeypatch.setattr(AgentRun, "restore", pause_after_restore)
        monkeypatch.setattr(AgentWorkflow, "get_state", track_read)
        future = pool.submit(graph.resume, _config(), approval_id, first)
        try:
            assert entered.wait(10)
            with pytest.raises(CheckpointError, match="^thread_busy$"):
                if second == "invoke":
                    peer.invoke(QUERY, _config())
                else:
                    peer.resume(_config(), approval_id, second)
            assert reads == [graph]
        finally:
            release.set()
        result = future.result(timeout=10)
        expected = "completed" if first == "approve" else "rejected"
        assert result["status"] == peer.get_state(_config()).values["status"] == expected
        with pytest.raises(CheckpointError, match="approval_not_pending"):
            peer.resume(_config(), approval_id, "approve")
        assert called == (["read_voltage"] if first == "approve" else [])


def test_concurrent_invoke_blocks_resume_but_allows_another_thread_id():
    client, tools, called = _dependencies()
    entered, release = Event(), Event()

    def pause_model(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        return _batch("read_voltage")

    client.invoke.side_effect = pause_model
    other_client, other_tools, _ = _dependencies(_answer())
    with open_checkpointer("memory") as saver, ThreadPoolExecutor(1) as pool:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        peer = build_agent_workflow(other_client, other_tools, checkpointer=saver, approval_tools=POLICY)
        future = pool.submit(graph.invoke, QUERY, _config())
        try:
            assert entered.wait(10)
            with pytest.raises(CheckpointError, match="^thread_busy$"):
                peer.resume(_config(), "stale", "approve")
            with pytest.raises(CheckpointError, match="^thread_busy$"):
                graph.invoke(QUERY, _config())
            assert peer.invoke(QUERY, _config("independent"))["status"] == "completed"
        finally:
            release.set()
        pending = future.result(timeout=10)
        assert peer.resume(_config(), pending["approval_id"], "reject")["status"] == "rejected"
        assert not called


@pytest.mark.parametrize("failure", [RuntimeError, KeyboardInterrupt])
def test_concurrent_admission_released_after_restore_failure(monkeypatch, failure):
    client, tools, called = _dependencies(_batch("read_voltage"), _answer())
    with open_checkpointer("memory") as saver:
        graph = build_agent_workflow(client, tools, checkpointer=saver, approval_tools=POLICY)
        approval_id = graph.invoke(QUERY, _config())["approval_id"]
        with monkeypatch.context() as patch:
            patch.setattr(AgentRun, "restore", Mock(side_effect=failure))
            with pytest.raises(failure):
                graph.resume(_config(), approval_id, "approve")
        assert not called
        assert graph.resume(_config(), approval_id, "approve")["status"] == "completed"
        assert called == ["read_voltage"]
