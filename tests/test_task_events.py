"""Offline SSE protocol checks and opt-in PostgreSQL event acceptance."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import multiprocessing as mp
from threading import Event
from types import SimpleNamespace

import pytest

from stm32_diagnostic_agent.tasks.events import HEARTBEAT, RETRY, encode_event, parse_cursor, project_progress
from tests.test_long_tasks import DSN, postgres
from tests.test_mcp_client import run_async

pg = pytest.mark.skipif(not DSN, reason="set STM32_TASK_TEST_DSN for PostgreSQL")


@pytest.mark.parametrize(("header", "after", "expected"), [(None, None, 0), (None, "12", 12),
                                                          ("0", "42", 0), ("33", "invalid", 33)])
def test_cursor_priority(header, after, expected):
    assert parse_cursor(header, after) == expected


@pytest.mark.parametrize("value", ["-1", "+2", "1.1", "NaN", "9223372036854775808", "9" * 100, ""])
def test_invalid_cursor(value):
    with pytest.raises(ValueError, match="invalid_event_cursor"):
        parse_cursor(value, "1")


def test_projection_and_framing():
    job = {"id": "task", "trace": "attempt", "thread_id": "thread"}
    event = SimpleNamespace(task_id="task", trace_id="attempt", thread_id="thread", kind="finished",
                            sequence=1, status="completed", reason="private detail")
    assert project_progress(job, event) == {"status": "completed"}
    event.status = "secret"
    assert project_progress(job, event) == {}
    event.kind, event.node = "node_completed", "call_model"
    assert project_progress(job, event) == {"node": "call_model"}
    event.node = "private detail"
    assert project_progress(job, event) is None
    event.trace_id = "different"
    assert project_progress(job, event) is None
    row = dict(event_id=108, task_id="task", trace_id=None, sequence=None, kind="task_status_changed",
               data={"status": "SUCCEEDED"}, created_at=datetime.now(timezone.utc), worker="private")
    frame = encode_event(row)
    assert frame.startswith("id: 108\nevent: task_status_changed\ndata: ") and frame.endswith("\n\n")
    assert json.loads(frame.splitlines()[2][6:])["data"] == {"status": "SUCCEEDED"}
    assert "private" not in frame
    assert RETRY == "retry: 3000\n\n" and HEARTBEAT == ": heartbeat\n\n"


def test_cancelled_sse_waiter_holds_capacity_until_query_exits(run_async):
    pytest.importorskip("fastapi")
    pytest.importorskip("langgraph.checkpoint.postgres")
    import asyncio
    from stm32_diagnostic_agent.tasks.api import create_app

    entered, release = Event(), Event()

    class BlockingRepository:
        def read_events(self, owner, task_id, cursor, *, validate):
            if task_id == "first":
                entered.set()
                assert release.wait(5)
            return "SUCCEEDED", []

    async def check():
        app = create_app("", lambda: "owner", None)
        app.state.event_slots = asyncio.Semaphore(1)
        app.state.tasks = SimpleNamespace(repo=BlockingRepository())
        endpoint = next(route.endpoint for route in app.routes if route.path == "/tasks/{task_id}/events")
        with ThreadPoolExecutor(1) as pool:
            app.state.event_pool = pool
            first = asyncio.create_task(endpoint("first", "owner", None, None))
            try:
                async with asyncio.timeout(3):
                    while not entered.is_set():
                        await asyncio.sleep(0.01)
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first
                assert app.state.event_slots.locked()
                second = asyncio.create_task(endpoint("second", "owner", None, None))
                await asyncio.sleep(0)
                assert not second.done()
            finally:
                release.set()
            assert (await asyncio.wait_for(second, 3)).status_code == 204
            assert not app.state.event_slots.locked()

    run_async(check())


def test_slow_consumer_drains_current_batch_before_reading_next(run_async):
    pytest.importorskip("fastapi")
    pytest.importorskip("langgraph.checkpoint.postgres")
    import asyncio
    from stm32_diagnostic_agent.tasks.api import create_app

    read_cursors = []

    class Repository:
        def read_events(self, owner, task_id, cursor, *, validate):
            read_cursors.append(cursor)
            end = 100 if cursor == 0 else 101
            return "SUCCEEDED", [
                dict(event_id=n, task_id=task_id, trace_id=None, sequence=None,
                     kind="task_status_changed", data={"status": "SUCCEEDED"},
                     created_at=datetime.now(timezone.utc))
                for n in range(cursor + 1, end + 1)
            ]

    async def check():
        app = create_app("", lambda: "owner", None)
        app.state.event_slots = asyncio.Semaphore(1)
        app.state.tasks = SimpleNamespace(repo=Repository())
        endpoint = next(route.endpoint for route in app.routes if route.path == "/tasks/{task_id}/events")
        with ThreadPoolExecutor(1) as pool:
            app.state.event_pool = pool
            response = await endpoint("task", "owner", None, None)
            stream = response.body_iterator
            assert await anext(stream) == RETRY
            for n in range(1, 101):
                assert (await anext(stream)).startswith(f"id: {n}\n")
                assert read_cursors == [0]
            assert (await anext(stream)).startswith("id: 101\n")
            with pytest.raises(StopAsyncIteration):
                await anext(stream)
            assert read_cursors == [0, 100]

    run_async(check())


@pg
def test_progress_is_ordered_deduplicated_and_fenced(postgres):
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.database import OwnershipLost

    repo, _ = postgres
    task = repo.submit("owner", "progress", "one", "query")
    job = repo.claim("first", 30)
    task_id = task["id"]
    started = Event()

    def competing_writer():
        started.set()
        repo.append_progress(job, "node_completed", 2, {"node": "finalize"})

    _, initial = repo.read_events("owner", task_id, 0)
    with ThreadPoolExecutor(1) as pool:
        with repo.session.begin() as session:
            repo.guard(session, job)
            session.execute(text("""INSERT INTO agent_events(task_id,trace_id,sequence,kind,data)
                                 VALUES (:id,:trace,1,'resumed','{}')"""), job)
            target = pool.submit(competing_writer)
            assert started.wait(2)
            assert repo.read_events("owner", task_id, initial[-1]["event_id"])[1] == []
        target.result(timeout=5)
    repo.append_progress(job, "resumed", 1, {})
    _, progress = repo.read_events("owner", task_id, initial[-1]["event_id"])
    assert [e["sequence"] for e in progress] == [1, 2]
    assert progress[0]["event_id"] < progress[1]["event_id"]
    with pytest.raises(OwnershipLost):
        repo.append_progress({**job, "trace": "wrong"}, "resumed", 3, {})
    with repo.session.begin() as session:
        session.execute(text("UPDATE agent_tasks SET lease=clock_timestamp()-interval '1 second'"))
    with pytest.raises(OwnershipLost):
        repo.append_progress(job, "resumed", 3, {})
    repo.expire()
    replacement = repo.claim("second", 30)
    with pytest.raises(OwnershipLost):
        repo.append_progress(job, "resumed", 3, {})
    repo.append_progress(replacement, "resumed", 1, {})
    _, events = repo.read_events("owner", task_id, 0)
    assert [e["data"]["status"] for e in events if e["kind"] == "task_status_changed"] == [
        "RUNNING", "QUEUED", "RUNNING",
    ]
    assert [e["trace_id"] for e in events if e["sequence"] == 1] == [job["trace"], replacement["trace"]]
    assert len(repo.read_events("owner", task_id, 0, 2)[1]) == 2


@pg
def test_critical_event_rolls_back_business_transaction(postgres):
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError

    repo, _ = postgres
    task = repo.submit("owner", "rollback", "once", "query")
    assert repo.submit("owner", "rollback", "once", "query")["id"] == task["id"]
    with repo.session.begin() as session:
        session.execute(text("""ALTER TABLE agent_events ADD CONSTRAINT reject_status
                              CHECK (kind <> 'task_status_changed')"""))
    with pytest.raises(DBAPIError):
        repo.claim("worker", 30)
    with pytest.raises(DBAPIError):
        repo.request("owner", task["id"])
    status, rows = repo.read_events("owner", task["id"], 0)
    assert status == "QUEUED" and [item["kind"] for item in rows] == ["task_created"]
    assert not repo.get("owner", task["id"])["cancel"]
    with repo.session.begin() as session:
        session.execute(text("ALTER TABLE agent_events DROP CONSTRAINT reject_status"))
    repo.request("owner", task["id"])
    repo.request("owner", task["id"])
    status, rows = repo.read_events("owner", task["id"], 0)
    assert status == "CANCELLED"
    assert [item["kind"] for item in rows] == ["task_created", "cancel_requested", "task_status_changed"]


@pg
def test_progress_storage_failure_is_best_effort_but_ownership_loss_stops(postgres):
    from sqlalchemy import text
    from stm32_diagnostic_agent.execution import ExecutionStopped
    from stm32_diagnostic_agent.service import ServiceEvent
    from stm32_diagnostic_agent.tasks.runtime import Control, Runtime
    from tests.test_long_tasks import workflow

    repo, dsn = postgres
    task_id = repo.submit("owner", "event-failure", "one", "measure")["id"]
    with repo.session.begin() as session:
        session.execute(text("ALTER TABLE agent_events ADD CHECK (trace_id IS NULL)"))
    job = repo.claim("worker", 30)
    runtime = Runtime(repo, dsn, workflow)
    control = Control(repo, job)
    outcome = runtime._execute(control)
    assert outcome[0] == "WAITING_APPROVAL" and not control.stop.is_set()
    runtime._finish(job, outcome)
    status, rows = repo.read_events("owner", task_id, 0)
    assert status == "WAITING_APPROVAL" and all(event["trace_id"] is None for event in rows)
    progress = ServiceEvent("resumed", 1, job["id"], job["thread_id"], job["trace"])
    with pytest.raises(ExecutionStopped):
        control.progress(progress)
    assert control.stop.is_set()


@pg
def test_business_events_for_approval_and_recovery(postgres):
    from langchain_core.tools import tool
    from sqlalchemy import text
    from sqlalchemy.exc import DBAPIError
    from stm32_diagnostic_agent.tasks.checkpoints import open_saver
    from stm32_diagnostic_agent.tasks.runtime import Control, Runtime
    from stm32_diagnostic_agent.tools.registry import ToolRegistry
    from stm32_diagnostic_agent.workflow import build_agent_workflow
    from tests.test_long_tasks import Model

    repo, dsn = postgres
    task_id = repo.submit("owner", "approval-events", "once", "query")["id"]
    side_effects = []

    @tool
    def read_voltage(device_id: str) -> str:
        """Record a simulated side effect for the recovery test."""
        side_effects.append(device_id)
        return "simulated effect recorded"

    def workflow(saver):
        registry = ToolRegistry()
        registry.register(read_voltage)
        return build_agent_workflow(Model(), registry, checkpointer=saver,
                                    approval_tools=frozenset({"read_voltage"}))

    runtime = Runtime(repo, dsn, workflow, side_effect_tools=frozenset({"read_voltage"}))

    def control(job):
        bound = Control(repo, job)
        bound.side_effect_tools = runtime.side_effect_tools
        return bound

    job = repo.claim("worker", 30)
    outcome = runtime._execute(control(job))
    assert outcome[0] == "WAITING_APPROVAL"
    status, rows = repo.read_events("owner", task_id, 0)
    assert status == "RUNNING"
    assert not any(row["data"].get("status") == "WAITING_APPROVAL" for row in rows)
    runtime._finish(job, outcome)
    repo.request("owner", task_id, approval_id=outcome[1]["approval_id"], decision="approve")
    job = repo.claim("next", 30)
    outcome = runtime._execute(control(job))
    assert outcome[0] == "SUCCEEDED"
    with repo.session.begin() as session:
        session.execute(text("""ALTER TABLE agent_events ADD CONSTRAINT reject_final_event
                              CHECK (kind <> 'task_status_changed' OR data->>'status' <> 'SUCCEEDED')"""))
    with pytest.raises(DBAPIError):
        runtime._finish(job, outcome)
    status, before_recovery = repo.read_events("owner", task_id, 0)
    assert status == "RUNNING" and all(event["data"].get("status") != "SUCCEEDED" for event in before_recovery)
    with open_saver(dsn) as saver:
        snapshot = workflow(saver).get_state({"configurable": {"thread_id": job["thread_id"]}})
        assert snapshot.values["status"] in {"completed", "insufficient"} and not snapshot.next
        assert snapshot.metadata["business_task_id"] == task_id
    with repo.session.begin() as session:
        session.execute(text("ALTER TABLE agent_events DROP CONSTRAINT reject_final_event"))
        session.execute(text("UPDATE agent_tasks SET lease=clock_timestamp()-interval '1 second'"))
    repo.expire()
    runtime._reconcile_one()
    status, rows = repo.read_events("owner", task_id, 0)
    assert status == "SUCCEEDED"
    assert [row["data"]["status"] for row in rows if row["kind"] == "task_status_changed"] == [
        "RUNNING", "WAITING_APPROVAL", "QUEUED", "RUNNING", "NEEDS_REVIEW", "SUCCEEDED",
    ]
    assert [row["data"] for row in rows if row["kind"] == "approval_decided"] == [{"decision": "approve"}]
    assert side_effects == ["SIM-002"]
    assert repo.claim("replacement", 30) is None
    with repo.session() as session:
        approval = session.execute(text("SELECT decision,consumed FROM agent_approvals")).one()
        assert tuple(approval) == ("approve", 1)
        tool_row = session.execute(text("SELECT status,side_effect,result FROM agent_tool_executions")).one()
        assert tool_row.status == "RECORDED" and tool_row.side_effect == 1
        assert "simulated effect recorded" in str(tool_row.result["content"])
    segment_starts = [row["trace_id"] for row in rows if row["sequence"] == 1]
    assert len(set(segment_starts)) == 2 and segment_starts[-1] == job["trace"]


@pg
def test_upgrade_populated_0002_without_fabricating_history():
    from pathlib import Path
    from uuid import uuid4
    import psycopg
    from alembic import command
    from alembic.config import Config
    from langgraph.checkpoint.base import empty_checkpoint
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.checkpoints import open_saver
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.migrate import migrate

    schema = "stm32_event_upgrade_" + uuid4().hex
    dsn = DSN + ("&" if "?" in DSN else "?") + f"options=-csearch_path%3D{schema}"
    cfg = Config()
    cfg.set_main_option("script_location", str(Path("src/stm32_diagnostic_agent/tasks/migrations").resolve()))
    cfg.attributes["dsn"] = dsn
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute(f'CREATE SCHEMA "{schema}"')
        repo = Repository(dsn)
        try:
            with repo.engine.connect() as connection:
                cfg.attributes["connection"] = connection
                command.upgrade(cfg, "0002_checkpoint_provenance")
            with psycopg.connect(dsn, autocommit=True) as writer:
                assert writer.execute("SELECT to_regclass('agent_events')").fetchone()[0] is None
                writer.execute("INSERT INTO agent_sessions(thread_id,owner) VALUES ('legacy','owner')")
                writer.execute("""INSERT INTO agent_tasks(id,thread_id,owner,idem,query,request_hash,
                    status,worker,trace,token,lease) VALUES ('legacy','legacy','owner','old','q','hash',
                    'RUNNING','previous','legacy-trace',1,clock_timestamp()+interval '30 seconds')""")
            legacy = {"id": "legacy", "worker": "previous", "trace": "legacy-trace", "token": 1}
            with open_saver(dsn, legacy) as saver:
                checkpoint = empty_checkpoint()
                checkpoint["channel_values"]["sample"] = [1, 2]
                checkpoint["channel_versions"]["sample"] = "1"
                cfg_cp = saver.put({"configurable": {"thread_id": "legacy", "checkpoint_ns": ""}},
                                   checkpoint, {"source": "input", "step": -1, "parents": {}}, {"sample": "1"})
                saver.put_writes(cfg_cp, [("sample", 1)], "node")
                saver.conn.execute("UPDATE agent_tasks SET status='SUCCEEDED' WHERE id='legacy'")
            migrate(dsn)
            migrate(dsn)
            assert repo.read_events("owner", "legacy", 0, validate=True) == ("SUCCEEDED", [])
            with repo.session() as session:
                cache = session.execute(text("""
                    SELECT s.cache_size FROM pg_sequences s
                    WHERE format('%I.%I', s.schemaname, s.sequencename)::regclass
                        = pg_get_serial_sequence('agent_events', 'event_id')::regclass
                """)).scalar_one()
                assert cache == 1
            with open_saver(dsn, legacy) as saver:
                assert saver.get_tuple(cfg_cp).pending_writes == [("node", "sample", 1)]
                assert saver.get_tuple(cfg_cp).checkpoint["channel_values"]["sample"] == [1, 2]
                with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
                    saver.put_writes(cfg_cp, [("stale", 2)], "node")
        finally:
            repo.engine.dispose()
            db.execute(f'DROP SCHEMA "{schema}" CASCADE')


def _sse_worker(dsn, listener, stop, entered, release):
    from threading import Thread
    from fastapi import Header
    from langchain_core.messages import AIMessage
    import uvicorn
    from stm32_diagnostic_agent.tasks.api import create_app
    from stm32_diagnostic_agent.tools.catalog import create_tool_registry
    from stm32_diagnostic_agent.workflow import build_agent_workflow

    def identity(x_test_user: str = Header()):
        return x_test_user

    class Model:
        def invoke(self, *args, **kwargs):
            entered.set()
            assert release.wait(35)
            return AIMessage(content="simulated result")

    def workflow(saver):
        return build_agent_workflow(Model(), create_tool_registry(), checkpointer=saver)

    server = uvicorn.Server(uvicorn.Config(create_app(dsn, identity, workflow), log_level="warning"))

    def shutdown():
        stop.wait()
        server.should_exit = True

    Thread(target=shutdown, daemon=True).start()
    server.run(sockets=[listener])


def _frames(response):
    for line in response.iter_lines():
        if line.startswith("data: "):
            yield json.loads(line[6:])


@pg
def test_live_http_cross_worker_disconnect_replay_and_terminal(postgres, monkeypatch):
    from contextlib import ExitStack
    import socket
    import time
    import httpx
    from sqlalchemy import text
    from tests.test_mcp_client import ORIGINAL_CONNECT, ORIGINAL_CONNECT_EX

    repo, dsn = postgres
    ctx = mp.get_context("spawn")
    stop, entered, release = ctx.Event(), ctx.Event(), ctx.Event()
    headers = {"X-Test-User": "owner"}
    with ExitStack() as stack:
        sockets = [stack.enter_context(socket.socket()) for _ in range(2)]
        for listener in sockets:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
        addresses = [listener.getsockname() for listener in sockets]

        def restrict(method):
            def connect(sock, address):
                assert address in addresses
                return method(sock, address)
            return connect

        monkeypatch.setattr(socket.socket, "connect", restrict(ORIGINAL_CONNECT))
        monkeypatch.setattr(socket.socket, "connect_ex", restrict(ORIGINAL_CONNECT_EX))
        children = [ctx.Process(target=_sse_worker, args=(dsn, listener, stop, entered, release))
                    for listener in sockets]
        for child in children:
            child.start()
        try:
            clients = [stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}",
                                                      timeout=25, trust_env=False))
                       for _, port in addresses]
            a, b = clients
            request = a.post("/tasks", headers={**headers, "Idempotency-Key": "one"},
                             json={"thread_id": "sse", "query": "measure"})
            assert request.status_code == 202
            task = request.json()["task_id"]
            url = f"/tasks/{task}/events"
            assert entered.wait(10)
            with a.stream("GET", url, headers=headers) as response:
                assert response.status_code == 200 and response.headers["content-type"].startswith("text/event-stream")
                reader = _frames(response)
                first = next(reader)
                assert first["kind"] == "task_created"
                progress = next(event for event in reader if event["kind"] == "node_completed")
                assert progress["data"]["node"] == "validate_input"
            original = repo.get("owner", task)
            assert original["status"] == "RUNNING"
            assert b.get(url, headers={"X-Test-User": "other"}).status_code == 404
            assert b.get(url + "?after=9223372036854775807", headers=headers).status_code == 400
            assert b.get(url, headers={**headers, "Last-Event-ID": "-1"}).status_code == 400
            with b.stream("GET", url + "?after=0",
                          headers={**headers, "Last-Event-ID": str(first["event_id"])}) as response:
                reader = _frames(response)
                assert next(reader)["data"] == {"status": "RUNNING"}
                # A second open subscription shares the durable stream across processes.
                with a.stream("GET", url, headers=headers) as concurrent:
                    assert next(_frames(concurrent))["event_id"] == first["event_id"]
                    deadline = time.monotonic() + 8
                    while repo.get("owner", task)["heartbeat"] <= original["heartbeat"]:
                        assert time.monotonic() < deadline
                        time.sleep(0.05)
                    with repo.session() as session:
                        assert session.execute(text("""SELECT count(*) FROM pg_stat_activity
                            WHERE pid<>pg_backend_pid() AND state='idle in transaction'
                              AND query LIKE '%LEFT JOIN LATERAL%'""")).scalar_one() == 0
                    release.set()
                    remaining = list(reader)
            assert any(e["event_id"] == progress["event_id"] for e in remaining)
            assert remaining[-1]["data"] == {"status": "SUCCEEDED"}
            ids = [e["event_id"] for e in remaining]
            assert ids == sorted(set(ids))
            assert b.get(url, headers={**headers, "Last-Event-ID": str(ids[-1])}).status_code == 204
        finally:
            release.set()
            stop.set()
            for child in children:
                child.join(12)
                if child.is_alive():
                    child.terminate()
                    child.join(5)
        assert [child.exitcode for child in children] == [0, 0]
