
"""Opt-in PostgreSQL acceptance tests, isolated per test schema."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import multiprocessing as mp
import os
import time
from uuid import uuid4

import pytest
from tests.test_mcp_agent import allow_portal_socketpair

DSN = os.getenv("STM32_TASK_TEST_DSN")
pytestmark = pytest.mark.skipif(not DSN, reason="set STM32_TASK_TEST_DSN for isolated PostgreSQL tests")
if DSN:
    import psycopg
    from fastapi import Header
    from fastapi.testclient import TestClient
    from langchain_core.messages import AIMessage
    from langgraph.checkpoint.base import empty_checkpoint
    from sqlalchemy import text

    from stm32_diagnostic_agent.tasks.api import create_app
    from stm32_diagnostic_agent.tasks.checkpoints import open_saver
    from stm32_diagnostic_agent.tasks.database import Repository, TaskError
    from stm32_diagnostic_agent.tasks.migrate import migrate
    from stm32_diagnostic_agent.tasks.runtime import Runtime
    from stm32_diagnostic_agent.tools.catalog import create_tool_registry
    from stm32_diagnostic_agent.workflow import build_agent_workflow


@pytest.fixture
def postgres(monkeypatch):
    # The global offline fixture denies socket connections. PostgreSQL uses
    # libpq, and this explicit opt-in URL is validated by the test operator.
    allow_portal_socketpair(monkeypatch)
    schema = "stm32_test_" + uuid4().hex
    with psycopg.connect(DSN, autocommit=True) as conn:
        conn.execute(f'CREATE SCHEMA "{schema}"')
        dsn = DSN + ("&" if "?" in DSN else "?") + f"options=-csearch_path%3D{schema}"
        repo = Repository(dsn)
        try:
            migrate(dsn)
            migrate(dsn)
            yield repo, dsn
        finally:
            repo.engine.dispose()
            conn.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _claim(dsn, ready, start, output):
    # Windows spawn imports this module in each independent process.
    repo = Repository(dsn)
    ready.put(os.getpid())
    start.wait(20)
    job = repo.claim(str(os.getpid()), 30)
    output.put(job["id"] if job else None)
    repo.engine.dispose()


def test_four_process_claim_and_fenced_writes(postgres):
    repo, dsn = postgres
    task = repo.submit("owner", "thread-a", "one", "query")
    context = mp.get_context("spawn")
    ready, start, output = context.Queue(), context.Event(), context.Queue()
    children = [context.Process(target=_claim, args=(dsn, ready, start, output)) for _ in range(4)]
    for child in children:
        child.start()
    try:
        assert len({ready.get(timeout=45) for _ in children}) == 4
        start.set()
        assert [output.get(timeout=30) for _ in children].count(task["id"]) == 1
        for child in children:
            child.join(10)
            assert child.exitcode == 0
    finally:
        for child in children:
            if child.is_alive():
                child.terminate()
            child.join(10)
        ready.close()
        output.close()
    previous = repo.get("owner", task["id"])
    config = {"configurable": {"thread_id": task["thread_id"], "checkpoint_ns": ""}}
    with open_saver(dsn, previous) as old:
        cp = empty_checkpoint()
        saved = old.put(config, cp, {"source": "input", "step": -1, "parents": {}}, {})
        old.put_writes(saved, [("test", 1)], "node")
        with repo.session.begin() as s:
            s.execute(text("UPDATE agent_tasks SET lease=clock_timestamp()-interval '1 second'"))
        repo.expire()
        current = repo.claim("other", 30)
        assert current["token"] == previous["token"] + 1 and repo.renew(previous, 30) is None
        with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
            old.put(config, empty_checkpoint(), {"source": "input", "step": -1, "parents": {}}, {})
        with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
            old.put_writes(saved, [("stale", 2)], "node")
        assert old.get_tuple(config).pending_writes == [("node", "test", 1)]


def test_idempotency_owner_and_one_active_task(postgres):
    repo, _ = postgres
    with ThreadPoolExecutor(12) as pool:
        ids = list(pool.map(lambda _: repo.submit("owner", "thread-a", "key", "query")["id"], range(24)))
    assert len(set(ids)) == 1
    with pytest.raises(TaskError, match="idempotency_conflict"):
        repo.submit("owner", "thread-a", "key", "changed")
    with pytest.raises(TaskError, match="thread_busy"):
        repo.submit("owner", "thread-a", "different", "query")
    with pytest.raises(TaskError, match="not_found"):
        repo.request("stranger", ids[0])
    assert repo.request("owner", ids[0])["status"] == "CANCELLED"
    assert repo.claim("worker", 30) is None


def test_fenced_saver_protects_history_and_embeds_database_identity(postgres):
    repo, dsn = postgres
    thread_id = "history-protection"
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    repo.submit("owner", thread_id, "first", "first")
    first = repo.claim("first-worker", 30)
    runtime = Runtime(repo, dsn, workflow)
    checkpoint = empty_checkpoint()
    orphan = empty_checkpoint()
    orphan_config = {"configurable": {**config["configurable"], "checkpoint_id": orphan["id"]}}
    forged = {"source": "input", "step": -1, "parents": {}, "business_task_id": "forged",
              "execution_token": -1, "attempt_trace_id": "forged"}
    with open_saver(dsn, first) as saver:
        saved = saver.put(config, checkpoint, forged, {})
        current = saver.get_tuple(saved)
        assert current.metadata["business_task_id"] == first["id"]
        assert current.metadata["execution_token"] == first["token"]
        assert current.metadata["attempt_trace_id"] == first["trace"]
        saver.put_writes(saved, [("old", 1)], "node")
        saver.put_writes(orphan_config, [("unattached", 1)], "node")
    runtime._finish(first, ("SUCCEEDED", {}, None))
    repo.submit("owner", thread_id, "second", "second")
    second = repo.claim("second-worker", 30)
    with open_saver(dsn, second) as saver:
        with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
            saver.put(config, checkpoint, forged, {})
        with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
            saver.put_writes(saved, [("old", 2)], "node")
        with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
            saver.put(config, orphan, forged, {})
        for table in ("checkpoints", "checkpoint_writes", "checkpoint_blobs"):
            with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
                saver.conn.execute(f"TRUNCATE {table}")
        assert saver.get_tuple(saved).pending_writes == [("node", "old", 1)]


def test_fenced_checkpoint_transaction_excludes_expiry_until_commit(postgres):
    repo, dsn = postgres
    thread_id = "write-transaction"
    task = repo.submit("owner", thread_id, "one", "one")
    old = repo.claim("old", 2)
    config = {"configurable": {"thread_id": thread_id, "checkpoint_ns": ""}}
    with open_saver(dsn, old) as saver:
        with saver.conn.transaction():
            saved = saver.put(config, empty_checkpoint(), {"source": "input", "step": -1, "parents": {}}, {})
            saver.put_writes(saved, [("before_expiry", 1)], "node")
            # Observe the committed deadline from a separate session while
            # the saver transaction still owns the task row lock.
            with repo.session() as observer:
                observer.execute(text("SELECT pg_sleep(GREATEST(0, "
                                      "EXTRACT(EPOCH FROM (CAST(:lease AS timestamptz)-clock_timestamp()))))"),
                                 {"lease": old["lease"]})
            repo.expire()
            assert repo.claim("other", 30) is None
            assert repo.get("owner", task["id"])["trace"] == old["trace"]
            with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState), saver.conn.transaction():
                saver.put_writes(saved, [("after_expiry", 2)], "node")
        repo.expire()
        replacement = repo.claim("other", 30)
        assert replacement["token"] == old["token"] + 1
        assert repo.renew(old, 30) is None
        with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
            saver.put_writes(saved, [("after_takeover", 3)], "node")
        assert saver.get_tuple(saved).pending_writes == [("node", "before_expiry", 1)]


def test_uncertain_completion_never_adopts_an_earlier_task_checkpoint(postgres):
    from stm32_diagnostic_agent.tasks.runtime import Control

    repo, dsn = postgres

    class Model:
        def invoke(self, *args, **kwargs):
            return AIMessage(content="earlier answer")

    def factory(saver):
        return build_agent_workflow(Model(), create_tool_registry(), checkpointer=saver)

    runtime = Runtime(repo, dsn, factory)
    repo.submit("owner", "old-snapshot", "first", "first")
    first = repo.claim("first", 30)
    runtime._finish(first, runtime._execute(Control(repo, first)))
    second = repo.submit("owner", "old-snapshot", "second", "second")
    claim = repo.claim("second", 30)
    with repo.session.begin() as s:
        s.execute(text("UPDATE agent_attempts SET phase='STARTED' WHERE trace=:trace"), claim)
        s.execute(text("UPDATE agent_tasks SET lease=clock_timestamp()-interval '1 second' WHERE id=:id"), claim)
    repo.expire()
    runtime._reconcile_one()
    result = repo.get("owner", second["id"])
    assert result["status"] == "NEEDS_REVIEW" and result["result"] is None
    assert repo.claim("third", 30) is None
    with pytest.raises(TaskError, match="thread_busy"):
        repo.submit("owner", "old-snapshot", "third", "third")


class Model:
    def invoke(self, messages, **kwargs):
        if messages[-1].type == "tool":
            return AIMessage(content="Observed result")
        return AIMessage(content="", tool_calls=[
            {"name": "read_voltage", "args": {"device_id": "SIM-002"}, "id": uuid4().hex}
        ])


def workflow(saver):
    return build_agent_workflow(Model(), create_tool_registry(), checkpointer=saver,
                                approval_tools=frozenset({"read_voltage"}))


def wait_for(get, expected):
    end = time.monotonic() + 20
    while time.monotonic() < end:
        state = get()
        if state["status"] in expected:
            return state
        time.sleep(0.05)
    pytest.fail(f"last task state: {state['status']}, {state.get('error')}")


@contextmanager
def worker(repo, dsn, factory=workflow, **kwargs):
    runtime = Runtime(repo, dsn, factory, poll=0.05, heartbeat=0.25, lease=2, **kwargs)
    runtime.start()
    try:
        yield runtime
    finally:
        runtime.close()
        assert not runtime.thread.is_alive()


def test_approval_is_recoverable_across_runtimes(postgres):
    repo, dsn = postgres
    task_id = repo.submit("owner", "approval-thread", "approval", "measure")["id"]
    get = lambda: repo.get("owner", task_id)
    with worker(repo, dsn):
        pending = wait_for(get, {"WAITING_APPROVAL", "NEEDS_REVIEW"})
        assert pending["status"] == "WAITING_APPROVAL"
    def identity(x_test_user: str = Header()):
        return x_test_user

    url = f"/tasks/{task_id}/approvals/{pending['approval_id']}"
    with TestClient(create_app(dsn, identity, workflow)) as client:
        assert client.post(url, json={"decision": "approve"}, headers={"X-Test-User": "other"}).status_code == 404
        assert client.post(url, json={"decision": "approve"}, headers={"X-Test-User": "owner"}).status_code == 202
        assert client.post(url, json={"decision": "reject"}, headers={"X-Test-User": "owner"}).status_code == 409
        result = wait_for(get, {"SUCCEEDED", "NEEDS_REVIEW", "FAILED"})
        assert result["status"] == "SUCCEEDED"
        assert result["result"]["tool_call_count"] == 1
        assert result["result"]["model_call_count"] == 2


def test_http_accepts_100_distinct_identities_and_enforces_ownership(postgres):
    repo, dsn = postgres

    def identity(x_test_user: str = Header()):
        return x_test_user

    class Immediate:
        def invoke(self, *args, **kwargs):
            return AIMessage(content="Done")

    def immediate(saver):
        return build_agent_workflow(Immediate(), create_tool_registry(), checkpointer=saver)

    with TestClient(create_app(dsn, identity, immediate)) as client:
        def submit(number):
            return client.post("/tasks", headers={"X-Test-User": str(number), "Idempotency-Key": "one"},
                               json={"thread_id": f"http-{number}", "query": "check"})

        with ThreadPoolExecutor(20) as pool:
            responses = list(pool.map(submit, range(100)))
        assert all(response.status_code == 202 for response in responses)
        ids = [response.json()["task_id"] for response in responses]
        assert len(set(ids)) == 100
        assert client.get(f"/tasks/{ids[0]}", headers={"X-Test-User": "other"}).status_code == 404
        wait_for(lambda: repo.get("0", ids[0]), {"SUCCEEDED"})

def test_running_cancel_waits_for_model_thread_and_renews(postgres):
    from threading import Event

    repo, dsn = postgres
    entered, release = Event(), Event()

    class Slow:
        def invoke(self, messages, **kwargs):
            if "first" in str(messages[-1].content):
                entered.set()
                assert release.wait(12)
            return AIMessage(content="Done")

    def factory(saver):
        return build_agent_workflow(Slow(), create_tool_registry(), checkpointer=saver)

    first = repo.submit("owner", "first", "first", "first")["id"]
    second = repo.submit("owner", "second", "second", "second")["id"]
    with worker(repo, dsn, factory, slots=1):
        try:
            assert entered.wait(10)
            before = repo.get("owner", first)["heartbeat"]
            end = time.monotonic() + 5
            while repo.get("owner", first)["heartbeat"] <= before:
                assert time.monotonic() < end
                time.sleep(0.03)
            repo.request("owner", first)
            assert repo.get("owner", first)["status"] == "RUNNING"
            assert repo.get("owner", second)["status"] == "QUEUED"
        finally:
            release.set()
        wait_for(lambda: repo.get("owner", first), {"CANCELLED"})
        wait_for(lambda: repo.get("owner", second), {"SUCCEEDED"})


def test_cancel_waiting_approval_closes_conversation(postgres):
    repo, dsn = postgres
    task_id = repo.submit("owner", "cancel-approval", "one", "measure")["id"]
    with worker(repo, dsn):
        wait_for(lambda: repo.get("owner", task_id), {"WAITING_APPROVAL"})
        repo.request("owner", task_id)
        wait_for(lambda: repo.get("owner", task_id), {"CANCELLED"})
        second = repo.submit("owner", "cancel-approval", "two", "measure again")
        wait_for(lambda: repo.get("owner", second["id"]), {"WAITING_APPROVAL"})


def test_cancel_after_resume_claim_before_approval_consumption(postgres):
    from stm32_diagnostic_agent.tasks.runtime import Control

    repo, dsn = postgres
    task_id = repo.submit("owner", "cancel-claimed", "one", "measure")["id"]
    with worker(repo, dsn):
        pending = wait_for(lambda: repo.get("owner", task_id), {"WAITING_APPROVAL"})
    approval_id = pending["approval_id"]
    repo.request("owner", task_id, approval_id=approval_id, decision="approve")
    claim = repo.claim("manual", 30)
    assert claim["action"] == "RESUME"
    repo.request("owner", task_id)
    runtime = Runtime(repo, dsn, workflow)
    runtime._finish(claim, runtime._execute(Control(repo, claim)))
    assert repo.get("owner", task_id)["action"] == "CLOSE_APPROVAL"
    with repo.session() as s:
        assert s.execute(text("SELECT consumed FROM agent_approvals")).scalar_one() == 0
    with worker(repo, dsn):
        wait_for(lambda: repo.get("owner", task_id), {"CANCELLED"})
    with repo.session() as s:
        assert s.execute(text("SELECT count(*) FROM agent_tool_executions")).scalar_one() == 0


def test_lost_tool_reply_freezes_session(postgres):
    from langchain_core.tools import tool
    from stm32_diagnostic_agent.tools.registry import ToolRegistry

    repo, dsn = postgres
    calls = []

    @tool
    def simulate_write(device_id: str) -> str:
        """Simulated side effect with no acknowledgement."""
        calls.append(device_id)
        raise TimeoutError("simulated lost acknowledgement")

    class SimulatedModel:
        def invoke(self, *args, **kwargs):
            return AIMessage(content="", tool_calls=[
                {"name": "simulate_write", "args": {"device_id": "simulation"}, "id": "test-effect"}
            ])

    def factory(saver):
        tools = ToolRegistry()
        tools.register(simulate_write)
        return build_agent_workflow(SimulatedModel(), tools, checkpointer=saver)

    task_id = repo.submit("owner", "effect", "one", "simulate")["id"]
    with worker(repo, dsn, factory, side_effect_tools=frozenset({"simulate_write"})):
        wait_for(lambda: repo.get("owner", task_id), {"NEEDS_REVIEW"})
    with repo.session() as s:
        assert s.execute(text("SELECT status FROM agent_tool_executions")).scalar_one() == "UNKNOWN"
    assert calls == ["simulation"]
    with pytest.raises(TaskError, match="thread_busy"):
        repo.submit("owner", "effect", "two", "simulate again")

def _abandoned_claim(dsn, pipe, started):
    from stm32_diagnostic_agent.tasks.runtime import Control

    repo = Repository(dsn)
    task = repo.claim("killed-worker", 3 if started else 1)
    if started:
        class Blocked:
            def invoke(self, *args, **kwargs):
                pipe.send(task["id"])
                time.sleep(60)

        def factory(saver):
            return build_agent_workflow(Blocked(), create_tool_registry(), checkpointer=saver)

        Runtime(repo, dsn, factory)._execute(Control(repo, task))
    else:
        pipe.send(task["id"])
    pipe.close()
    time.sleep(60)


@pytest.mark.parametrize("started", [False, True])
def test_killed_worker_leaves_claim_recoverable(postgres, started):
    repo, dsn = postgres
    task_id = repo.submit("owner", "kill", "kill", "measure")["id"]
    ctx = mp.get_context("spawn")
    receive, send = ctx.Pipe(duplex=False)
    child = ctx.Process(target=_abandoned_claim, args=(dsn, send, started))
    child.start()
    send.close()
    try:
        assert receive.poll(30) and receive.recv() == task_id
    finally:
        child.terminate()
        child.join(10)
        receive.close()
    assert child.exitcode != 0 and not child.is_alive()
    with worker(repo, dsn):
        result = wait_for(lambda: repo.get("owner", task_id), {"NEEDS_REVIEW", "WAITING_APPROVAL"})
    assert result["status"] == ("NEEDS_REVIEW" if started else "WAITING_APPROVAL")
    assert result["token"] == (1 if started else 2)


def test_reconcile_completed_checkpoint_without_replaying(postgres):
    from stm32_diagnostic_agent.tasks.runtime import Control

    repo, dsn = postgres
    calls = []

    class Immediate:
        def invoke(self, *args, **kwargs):
            calls.append(1)
            return AIMessage(content="Durable answer")

    def factory(saver):
        return build_agent_workflow(Immediate(), create_tool_registry(), checkpointer=saver)

    task_id = repo.submit("owner", "recover-result", "one", "run")["id"]
    runtime = Runtime(repo, dsn, factory)
    job = repo.claim("abandoned", 30)
    assert runtime._execute(Control(repo, job))[0] == "SUCCEEDED"
    with repo.session.begin() as s:
        s.execute(text("UPDATE agent_tasks SET lease=clock_timestamp()-interval '1 second'"))
    repo.expire()
    runtime._reconcile_one()
    assert repo.get("owner", task_id)["status"] == "SUCCEEDED"
    assert repo.get("owner", task_id)["result"]["answer"] == "Durable answer"
    assert calls == [1]

def _http_worker(dsn, listener, stop):
    from threading import Thread
    import uvicorn

    def identity(x_test_user: str = Header()):
        return x_test_user

    class Immediate:
        def invoke(self, *args, **kwargs):
            return AIMessage(content="HTTP result")

    def factory(saver):
        return build_agent_workflow(Immediate(), create_tool_registry(), checkpointer=saver)

    server = uvicorn.Server(uvicorn.Config(create_app(dsn, identity, factory), log_level="warning"))

    def wait_shutdown():
        stop.wait()
        server.should_exit = True

    Thread(target=wait_shutdown, daemon=True).start()
    server.run(sockets=[listener])


def test_four_uvicorn_processes_survive_client_disconnect(postgres, monkeypatch):
    import socket
    import httpx
    from tests.test_mcp_client import ORIGINAL_CONNECT, ORIGINAL_CONNECT_EX

    repo, dsn = postgres
    ctx = mp.get_context("spawn")
    stop = ctx.Event()
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        address = listener.getsockname()

        def guarded(method):
            def connect(sock, target):
                assert target == address
                return method(sock, target)
            return connect

        monkeypatch.setattr(socket.socket, "connect", guarded(ORIGINAL_CONNECT))
        monkeypatch.setattr(socket.socket, "connect_ex", guarded(ORIGINAL_CONNECT_EX))
        processes = [ctx.Process(target=_http_worker, args=(dsn, listener, stop)) for _ in range(4)]
        for process in processes:
            process.start()
        try:
            url = f"http://127.0.0.1:{address[1]}"
            headers = {"X-Test-User": "http-user", "Idempotency-Key": "gone"}
            body = {"thread_id": "http-actual", "query": "measure"}
            with httpx.Client(base_url=url, trust_env=False, timeout=30) as client:
                accepted = client.post("/tasks", headers=headers, json=body)
                assert accepted.status_code == 202
            task_id = accepted.json()["task_id"]
            wait_for(lambda: repo.get("http-user", task_id), {"SUCCEEDED"})
            raw = b'{"thread_id":"http-disconnected","query":"measure"}'
            with socket.create_connection(address, timeout=5) as disconnected:
                disconnected.sendall(
                    b"POST /tasks HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                    b"X-Test-User: vanished\r\nIdempotency-Key: gone\r\nConnection: close\r\n"
                    + f"Content-Length: {len(raw)}\r\n\r\n".encode() + raw
                )
                disconnected.shutdown(socket.SHUT_WR)

            def vanished_task():
                with repo.session() as s:
                    found = s.execute(text("SELECT status,error FROM agent_tasks WHERE owner='vanished'")).mappings().first()
                    return dict(found) if found else {"status": "NOT_SUBMITTED"}

            wait_for(vanished_task, {"SUCCEEDED"})
            assert len({process.pid for process in processes if process.is_alive()}) == 4
        finally:
            stop.set()
            for process in processes:
                process.join(12)
                if process.is_alive():
                    process.terminate()
                    process.join(5)
        assert [process.exitcode for process in processes] == [0] * 4


def test_cancel_active_mcp_reaps_child(postgres, tmp_path, monkeypatch):
    from stm32_diagnostic_agent.mcp_client import StdioConfig

    repo, dsn = postgres
    script = tmp_path / "slow_mcp.py"
    script.write_text(
        "import asyncio, pathlib, os\n"
        "from mcp.server import MCPServer\n"
        "s=MCPServer('test')\n"
        "@s.tool()\n"
        "async def read_voltage(device_id: str) -> str:\n"
        "    pathlib.Path('started').write_text(str(os.getpid()))\n"
        "    await asyncio.sleep(30)\n"
        "    return 'late'\n"
        "s.run()\n", encoding="utf-8",
    )
    from mcp.client import stdio

    processes = []
    spawn = stdio._create_platform_compatible_process

    async def record(*args, **kwargs):
        process = await spawn(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(stdio, "_create_platform_compatible_process", record)

    class MCPModel:
        def invoke(self, *args, **kwargs):
            return AIMessage(content="", tool_calls=[
                {"name": "mcp_device__read_voltage", "args": {"device_id": "SIM-002"}, "id": "mcp-cancel"}
            ])

    def factory(saver):
        return build_agent_workflow(MCPModel(), create_tool_registry(), checkpointer=saver,
                                    mcp_config=StdioConfig(cwd=tmp_path, args=(str(script),)))

    task_id = repo.submit("owner", "mcp-cancel", "one", "run")["id"]
    with worker(repo, dsn, factory):
        end = time.monotonic() + 10
        while not (tmp_path / "started").exists():
            assert time.monotonic() < end
            time.sleep(0.05)
        repo.request("owner", task_id)
        wait_for(lambda: repo.get("owner", task_id), {"CANCELLED"})
    assert len(processes) == 1 and processes[0].returncode is not None

def test_confirmed_tool_result_is_reused_and_budget_reserved_once(postgres):
    from types import SimpleNamespace
    from langchain_core.messages import ToolMessage
    from stm32_diagnostic_agent.tasks.runtime import Control

    repo, _ = postgres
    repo.submit("owner", "tool-cache", "one", "run")
    job = repo.claim("worker", 30)
    first, second = Control(repo, job), Control(repo, job)
    counts, dispatches = SimpleNamespace(tool_call_count=0), []
    request = SimpleNamespace(tool_call={"id": "persisted-call", "name": "simulate", "args": {}},
                              runtime=SimpleNamespace(context=counts))

    def execute(_):
        dispatches.append(1)
        return ToolMessage(content="saved", tool_call_id="persisted-call", name="simulate")

    assert first.tool(request, execute) == second.tool(request, execute)
    assert dispatches == [1] and counts.tool_call_count == 1
    with repo.session() as s:
        assert s.execute(text("SELECT count(*) FROM agent_tool_executions")).scalar_one() == 1

def test_long_run_renews_across_lease_windows_and_times_out(postgres):
    from stm32_diagnostic_agent.config import ExecutionSettings

    repo, dsn = postgres

    class Slow:
        def invoke(self, *args, **kwargs):
            time.sleep(31)
            return AIMessage(content="late diagnostic")

    def factory(saver):
        return build_agent_workflow(Slow(), create_tool_registry(), checkpointer=saver,
                                    execution_settings=ExecutionSettings(task_timeout=30))

    task_id = repo.submit("owner", "actual-long-run", "long", "run")["id"]
    started = time.monotonic()
    with worker(repo, dsn, factory):
        initial = wait_for(lambda: repo.get("owner", task_id), {"RUNNING"})
        while time.monotonic() - started < 29:
            assert repo.get("owner", task_id)["status"] == "RUNNING"
            time.sleep(0.5)
        result = wait_for(lambda: repo.get("owner", task_id), {"TIMED_OUT"})
    assert result["token"] == initial["token"]
    assert (result["heartbeat"] - initial["heartbeat"]).total_seconds() > 25
    assert time.monotonic() - started >= 31
