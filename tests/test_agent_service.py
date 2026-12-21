"""使用真实编译图、模拟模型和本地 MCP 验证进程内服务。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import json
from threading import Barrier, Event
from unittest.mock import Mock

from langchain_core.messages import AIMessage, HumanMessage
import pytest

from stm32_diagnostic_agent.service import AgentService, AgentServiceError, ExecutionContext
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.workflow import agent_loop, build_agent_workflow
from stm32_diagnostic_agent.workflow.approval import approval_request
from stm32_diagnostic_agent.workflow.checkpoint import CheckpointError, open_checkpointer
from stm32_diagnostic_agent.workflow.reliability import AgentWorkflow
from tests.test_mcp_agent import MCP_NAMES, stdio_config, tool_call
from tests.test_mcp_client import stdio_processes

ALICE = ExecutionContext("alice", "task-a", "session-a", "trace-a")
BOB = ExecutionContext("bob", "task-b", "session-b", "trace-b")
OWNERS = {ALICE.thread_id: ALICE.user_id, BOB.thread_id: BOB.user_id}
PRIVATE = "private-service-test-marker"


def make_service(saver, model, **options):
    """用宿主固定的归属表、图配置和工具集组装服务。"""
    workflow = build_agent_workflow(model, create_tool_registry(), checkpointer=saver, **options)
    return AgentService(workflow, owner_of=OWNERS.get)


def answer(text="模拟诊断完成"):
    """返回指定正文的离线模型消息。"""
    return AIMessage(content=text)


def protected_call():
    """生成带私有调用 ID 和实际参数的待审批请求。"""
    return AIMessage(content="", tool_calls=[
        {"name": "read_voltage", "args": {"device_id": "SIM-002"}, "id": PRIVATE},
    ])


def test_invoke_and_project_public_result_and_status():
    """正常执行，且输出只包含显式公开字段。"""
    model = Mock()
    model.invoke.return_value = answer()
    with open_checkpointer("memory") as saver:
        service = make_service(saver, model)
        assert service.get_status(context=ALICE).status is None
        result = service.invoke({"query": PRIVATE}, context=ALICE)
        assert service.get_status(context=ALICE).status == "completed"

    assert (result.task_id, result.thread_id, result.trace_id) == ("task-a", "session-a", "trace-a")
    assert result.workflow_trace_id and result.workflow_trace_id != result.trace_id
    assert (result.status, result.answer, result.simulated) == ("completed", "模拟诊断完成", True)
    assert (result.model_call_count, result.tool_call_count) == (1, 0)
    assert asdict(result).keys() == {
        "task_id", "thread_id", "trace_id", "workflow_trace_id", "status", "exit_reason", "answer",
        "approval_id", "approval_tools", "source_chunk_ids", "model_call_count", "tool_call_count", "simulated",
    }
    assert PRIVATE not in json.dumps(asdict(result))


def test_resume_keeps_context_and_reuses_approval_and_budget():
    """暂停后在新执行段恢复，保留任务关联及既有计数，不公开工具原始数据。"""
    model = Mock()
    model.invoke.side_effect = [protected_call(), answer()]
    before, after = [], []
    resumed = replace(ALICE, trace_id="trace-a-resumed")
    with open_checkpointer("memory") as saver:
        service = make_service(saver, model, approval_tools=frozenset({"read_voltage"}))
        pending = service.invoke({"query": PRIVATE}, context=ALICE, progress=before.append)
        assert pending.status == "pending_approval" and pending.approval_id
        assert pending.approval_tools == ("read_voltage",) and pending.tool_call_count == 0
        assert service.get_status(context=ALICE).approval_id == pending.approval_id
        result = service.resume(pending.approval_id, "approve", context=resumed, progress=after.append)
        assert service.get_status(context=ALICE).approval_id is None

    assert result.status == "completed" and result.task_id == pending.task_id
    assert result.trace_id == resumed.trace_id and result.workflow_trace_id != pending.workflow_trace_id
    assert (result.model_call_count, result.tool_call_count) == (2, 1)
    assert (before[-1].kind, before[-1].status) == ("paused", "pending_approval")
    assert (after[0].kind, after[-1].kind) == ("resumed", "finished")
    public = json.dumps([asdict(item) for item in [pending, result, *before, *after]])
    assert PRIVATE not in public and "SIM-002" not in public and "2.8" not in public


def test_status_tracks_persisted_approval_interrupt_lifecycle(monkeypatch):
    """用真实检查点验证审批准备、正式中断和恢复后的状态投影。"""
    model = Mock()
    model.invoke.side_effect = [protected_call(), answer()]
    prepared, release = Event(), Event()
    real_interrupt = agent_loop.interrupt
    config = {"configurable": {"thread_id": ALICE.thread_id}}

    def hold_interrupt(value):
        """在正式中断前等待主线程检查已经持久化的审批记录。"""
        assert release.wait(10)
        return real_interrupt(value)

    with open_checkpointer("memory") as saver, ThreadPoolExecutor(1) as pool:
        save = saver.put

        def record_preparation(config, checkpoint, metadata, new_versions):
            """原保存操作完成后通知主线程，避免读取尚未提交的快照。"""
            saved = save(config, checkpoint, metadata, new_versions)
            if checkpoint["channel_values"].get("status") == "pending_approval":
                prepared.set()
            return saved

        monkeypatch.setattr(saver, "put", record_preparation)
        monkeypatch.setattr(agent_loop, "interrupt", hold_interrupt)
        workflow = build_agent_workflow(model, create_tool_registry(), checkpointer=saver,
                                        approval_tools=frozenset({"read_voltage"}))
        service = AgentService(workflow, owner_of=OWNERS.get)
        first = pool.submit(service.invoke, {"query": "模拟电压查询"}, context=ALICE)
        try:
            assert prepared.wait(10)
            before = workflow.get_state(config)
            assert before.values["status"] == "pending_approval" and before.values["approval_id"]
            assert before.next == ("human_review",) and not before.interrupts
            status = service.get_status(context=ALICE)
            assert status.status == "preparing_approval" and status.approval_id is None
        finally:
            release.set()

        pending = first.result(timeout=15)
        paused = workflow.get_state(config)
        assert paused.next == ("human_review",) and len(paused.interrupts) == 1
        interrupt = paused.interrupts[0]
        assert interrupt.value == approval_request(paused.values)
        status = service.get_status(context=ALICE)
        assert status.status == "pending_approval"
        assert status.approval_id == before.values["approval_id"] == pending.approval_id

        # 仅替换读取视图中的中断内容，验证单有一个中断仍不能公开旧审批。
        unrelated = replace(interrupt, value={**interrupt.value, "approval_id": "unrelated"})
        with monkeypatch.context() as patch:
            patch.setattr(AgentWorkflow, "get_state", Mock(return_value=paused._replace(interrupts=(unrelated,))))
            status = service.get_status(context=ALICE)
            assert status.status == "approval_unavailable" and status.approval_id is None

        resumed = replace(ALICE, trace_id="trace-a-resumed")
        result = service.resume(pending.approval_id, "approve", context=resumed)
        status = service.get_status(context=ALICE)
        assert result.status == status.status == "completed"
        assert status.approval_id is None and not workflow.get_state(config).interrupts
        assert result.tool_call_count == 1


def test_other_user_or_unknown_session_cannot_invoke_read_or_resume():
    """拒绝跨用户访问和未知会话，并保留真实待审批任务。"""
    model = Mock()
    model.invoke.return_value = protected_call()
    with open_checkpointer("memory") as saver:
        service = make_service(saver, model, approval_tools=frozenset({"read_voltage"}))
        pending = service.invoke({"query": "模拟诊断"}, context=ALICE)
        for context in (replace(BOB, thread_id=ALICE.thread_id), replace(BOB, thread_id="unknown")):
            with pytest.raises(AgentServiceError, match="^session_access_denied$"):
                service.invoke({"query": "拒绝请求"}, context=context)
            with pytest.raises(AgentServiceError, match="^session_access_denied$"):
                service.get_status(context=context)
            with pytest.raises(AgentServiceError, match="^session_access_denied$"):
                service.resume(pending.approval_id, "approve", context=context)
        assert service.get_status(context=ALICE).approval_id == pending.approval_id
    assert model.invoke.call_count == 1


@pytest.mark.parametrize("field", ["config", "configurable", "max_tool_calls", "approval_tools"])
def test_external_configuration_is_rejected(field):
    """调用参数和任务载荷均不能注入运行配置或权限。"""
    model = Mock()
    with open_checkpointer("memory") as saver:
        service = make_service(saver, model)
        with pytest.raises(AgentServiceError, match="^invalid_agent_input$"):
            service.invoke({"query": "模拟诊断", field: {}}, context=ALICE)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            service.invoke({"query": "模拟诊断"}, context=ALICE, **{field: {}})
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            service.resume("unused", "approve", context=ALICE, **{field: {}})
    model.invoke.assert_not_called()


def test_single_service_runs_two_tasks_concurrently_without_context_or_history_leak():
    """两个会话在同一图重叠执行，各自保留消息、计数和事件。"""
    rendezvous = Barrier(2, timeout=10)
    model = Mock()
    events_a, events_b = [], []

    def reply(messages, **options):
        """等待两个模型调用同时到达，并检查各自只收到自己的问题。"""
        rendezvous.wait()
        questions = [message.content for message in messages if isinstance(message, HumanMessage)]
        assert len(questions) == 1
        return answer(questions[0])

    model.invoke.side_effect = reply
    with open_checkpointer("memory") as saver, ThreadPoolExecutor(2) as pool:
        service = make_service(saver, model)
        first = pool.submit(service.invoke, {"query": "问题甲"}, context=ALICE, progress=events_a.append)
        second = pool.submit(service.invoke, {"query": "问题乙"}, context=BOB, progress=events_b.append)
        a, b = first.result(timeout=15), second.result(timeout=15)
    assert [item.answer for item in (a, b)] == ["问题甲", "问题乙"]
    assert [item.model_call_count for item in (a, b)] == [1, 1]
    assert a.workflow_trace_id != b.workflow_trace_id
    for events, context in ((events_a, ALICE), (events_b, BOB)):
        assert all((event.task_id, event.trace_id) == (context.task_id, context.trace_id) for event in events)
        assert [event.sequence for event in events] == list(range(1, len(events) + 1))
        assert events[-1].kind == "finished"


def test_same_session_uses_workflow_admission_and_recovers_after_exit():
    """同一会话的重叠执行及恢复被拒绝，退出后允许下一轮。"""
    entered, release = Event(), Event()
    model = Mock()

    def reply(*args, **kwargs):
        """保持首个调用运行，给第二个请求制造确定的竞争窗口。"""
        entered.set()
        assert release.wait(10)
        return answer()

    model.invoke.side_effect = reply
    with open_checkpointer("memory") as saver, ThreadPoolExecutor(1) as pool:
        service = make_service(saver, model, approval_tools=frozenset({"read_voltage"}))
        first = pool.submit(service.invoke, {"query": "首轮"}, context=ALICE)
        try:
            assert entered.wait(10)
            with pytest.raises(CheckpointError, match="^thread_busy$"):
                service.invoke({"query": "重叠任务"}, context=ALICE)
            with pytest.raises(CheckpointError, match="^thread_busy$"):
                service.resume("not-admitted", "approve", context=ALICE)
        finally:
            release.set()
        assert first.result(timeout=15).status == "completed"
        assert service.invoke({"query": "后续任务"}, context=replace(ALICE, task_id="next")).status == "completed"
    assert model.invoke.call_count == 2


def test_events_have_stable_fields_and_terminal_order(caplog):
    """测试公开事件顺序及回调异常隔离，异常内容不进入日志。"""
    events = []
    model = Mock()
    model.invoke.return_value = answer()

    def broken_consumer(event):
        """模拟消费者失败，记录收到的第一个事件后抛错。"""
        events.append(event)
        raise RuntimeError(PRIVATE)

    with open_checkpointer("memory") as saver:
        service = make_service(saver, model)
        assert service.invoke({"query": "问题甲"}, context=ALICE, progress=broken_consumer).status == "completed"
        assert len(events) == 1 and PRIVATE not in caplog.text
        assert "已停止本次事件推送" in caplog.text
        events.clear()
        service.invoke({"query": "问题乙"}, context=BOB, progress=events.append)

    assert [event.node for event in events[:-1]] == ["validate_input", "call_model", "finalize"]
    assert [event.kind for event in events] == ["node_completed"] * 3 + ["finished"]
    assert [event.sequence for event in events] == [1, 2, 3, 4]
    assert asdict(events[-1]) == {
        "kind": "finished", "sequence": 4, "task_id": BOB.task_id, "thread_id": BOB.thread_id,
        "trace_id": BOB.trace_id, "node": None, "status": "completed", "reason": "completed",
    }


def test_unexpected_failure_releases_actual_mcp_subprocess_and_thread_admission(
    monkeypatch, stdio_config, stdio_processes,
):
    """从连接打开后的执行路径注入异常，验证服务脱敏和真实 stdio 回收。"""
    model = Mock()
    model.invoke.side_effect = [
        AIMessage(content="", tool_calls=[tool_call(MCP_NAMES[1], "mcp-after-failure")]), answer(),
    ]
    events = []

    def fail_after_open(*args):
        """确保异常发生在 MCP 子进程启动之后、首个图节点之前。"""
        assert len(stdio_processes) == 1 and stdio_processes[0].returncode is None
        raise RuntimeError(PRIVATE)

    with open_checkpointer("memory") as saver:
        service = make_service(saver, model, mcp_config=stdio_config)
        with monkeypatch.context() as patch:
            patch.setattr(AgentWorkflow, "_stream", fail_after_open)
            with pytest.raises(AgentServiceError, match="^execution_failed$") as failure:
                service.invoke({"query": "失败任务"}, context=ALICE, progress=events.append)
        assert failure.value.__suppress_context__
        assert [(item.kind, item.reason) for item in events] == [("failed", "execution_failed")]
        assert stdio_processes[0].returncode is not None
        result = service.invoke({"query": "下一轮"}, context=ALICE)
        assert (result.status, result.tool_call_count) == ("completed", 1)
    assert len(stdio_processes) == 2 and all(proc.returncode is not None for proc in stdio_processes)
