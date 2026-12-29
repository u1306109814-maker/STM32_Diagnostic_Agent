"""Chapter-six checks with independently addressable secure workers."""
from contextlib import ExitStack
import multiprocessing as mp
import os
import socket
from uuid import uuid4

import pytest

from tests.test_long_tasks import DSN, postgres
from tests.test_mcp_client import ORIGINAL_CONNECT, ORIGINAL_CONNECT_EX
from tests.test_mcp_client import run_async

REDIS = os.getenv("STM32_TASK_TEST_REDIS")


def test_request_telemetry_concurrent_and_safe(run_async, caplog):
    import asyncio
    from collections import Counter
    import httpx
    from fastapi import FastAPI, Request
    from stm32_diagnostic_agent.tasks.middleware import RequestTelemetry

    app = FastAPI()
    app.state.metrics = Counter()
    app.add_middleware(RequestTelemetry)

    @app.get("/ok/{task_id}")
    async def ok(request: Request, task_id: str):
        request.state.task_id = task_id
        await asyncio.sleep(0)
        return {"id": request.state.request_id}

    @app.get("/fail")
    async def fail():
        raise ValueError("private-user-content")

    async def check():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            responses = await asyncio.gather(*(client.get(f"/ok/{n}") for n in range(8)), client.get("/fail"))
        assert len({r.headers["x-request-id"] for r in responses}) == 9
        assert all(r.json()["id"] == r.headers["x-request-id"] for r in responses[:-1])
        assert responses[-1].status_code == 500 and responses[-1].json() == {"detail": "internal_error"}
        assert app.state.metrics["http_errors"] == app.state.metrics["http_exceptions"] == 1
        assert app.state.metrics["http_requests"] == 9
        assert "private-user-content" not in caplog.text
        for index, response in enumerate(responses[:-1]):
            assert f"request_id={response.headers['x-request-id']} task_id={index}" in caplog.text

    with caplog.at_level("INFO"):
        run_async(check())


@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
@pytest.mark.parametrize("revocation", ["disabled", "read_revoked"])
def test_queued_revocation_stops_before_model(postgres, revocation):
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Runtime, Control
    from stm32_diagnostic_agent.tools.catalog import create_tool_registry
    from stm32_diagnostic_agent.workflow import build_agent_workflow

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    calls = []

    class Model:
        def invoke(self, *args, **kwargs):
            calls.append(1)
            raise AssertionError("no model dispatch allowed")

    def factory(saver):
        return build_agent_workflow(Model(), create_tool_registry(), checkpointer=saver)

    try:
        repo.upsert_user("queued-owner", "viewer")
        repo.set_device_permission("queued-owner", "SIM-002", can_read=True)
        repo.submit("queued-owner", "queued", "one", "measure", device_id="SIM-002")
        if revocation == "disabled":
            repo.upsert_user("queued-owner", "viewer", enabled=False)
        else:
            repo.set_device_permission("queued-owner", "SIM-002")
        job = repo.claim("worker", 30)
        outcome = Runtime(repo, dsn, factory)._execute(Control(repo, job))
        assert outcome[0] == "NEEDS_REVIEW"
        assert calls == []
    finally:
        repo.engine.dispose()


def _secure_worker(dsn, redis_url, listener, stop):
    from threading import Thread
    import uvicorn
    from stm32_diagnostic_agent.tasks.api import create_app
    from stm32_diagnostic_agent.tasks.auth import build_jwt_dependency
    from tests.test_long_tasks import workflow
    from tests.test_task_security import SETTINGS

    app = create_app(dsn, build_jwt_dependency(SETTINGS), workflow, redis_url=redis_url)
    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=5))

    def close():
        stop.wait()
        server.should_exit = True

    Thread(target=close, daemon=True).start()
    server.run(sockets=[listener])


@pytest.mark.skipif(not DSN or not REDIS, reason="PostgreSQL and Redis required")
def test_four_secure_workers_live_approval_and_sse(postgres, monkeypatch):
    import json
    import time
    import httpx
    import redis
    from urllib.parse import urlsplit
    from stm32_diagnostic_agent.tasks.auth import issue_jwt
    from stm32_diagnostic_agent.tasks.database import Repository
    from tests.test_long_tasks import wait_for
    from tests.test_task_security import SETTINGS

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    owner, reviewer, admin = (uuid4().hex for _ in range(3))
    for user, role in ((owner, "viewer"), (reviewer, "approver"), (admin, "admin")):
        repo.upsert_user(user, role)
    repo.set_device_permission(owner, "SIM-002", can_read=True)
    repo.set_device_permission(reviewer, "SIM-002", can_approve=True)

    def headers(user, ttl=120):
        return {"Authorization": "Bearer " + issue_jwt(user, SETTINGS, ttl_seconds=ttl)}

    ctx = mp.get_context("spawn")
    stops = [ctx.Event() for _ in range(4)]
    with ExitStack() as stack:
        listeners = [stack.enter_context(socket.socket()) for _ in stops]
        for listener in listeners:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
        addresses = [listener.getsockname() for listener in listeners]
        redis_address = urlsplit(REDIS)

        def restrict(original):
            def connect(sock, address):
                assert address in addresses or address == (redis_address.hostname, redis_address.port)
                return original(sock, address)
            return connect

        monkeypatch.setattr(socket.socket, "connect", restrict(ORIGINAL_CONNECT))
        monkeypatch.setattr(socket.socket, "connect_ex", restrict(ORIGINAL_CONNECT_EX))
        workers = [ctx.Process(target=_secure_worker, args=(dsn, REDIS, listener, stop))
                   for listener, stop in zip(listeners, stops)]
        for worker in workers:
            worker.start()
        try:
            clients = [stack.enter_context(httpx.Client(base_url=f"http://127.0.0.1:{port}",
                                                        timeout=25, trust_env=False)) for _, port in addresses]
            ids = set()
            for client in clients:
                response = client.get("/health/ready")
                assert response.json() == {"status": "ready"}
                ids.add(response.headers["x-request-id"])
                assert client.get("/tasks/missing").status_code == 401
                metrics = client.get("/metrics", headers=headers(admin))
                assert metrics.json()["slots"] == 2 and metrics.json()["scope"] == "worker"
            assert len(ids) == 4 and len({worker.pid for worker in workers if worker.is_alive()}) == 4
            request = {"thread_id": "secure-live", "device_id": "SIM-002", "query": "measure"}
            request_headers = {**headers(owner), "Idempotency-Key": "one"}
            task = clients[0].post("/tasks", headers=request_headers, json=request)
            assert task.status_code == 202
            task_id = task.json()["task_id"]
            path = f"/tasks/{task_id}"
            assert clients[1].get(path, headers=headers(reviewer)).status_code == 404
            pending = wait_for(lambda: repo.get(owner, task_id), {"WAITING_APPROVAL", "NEEDS_REVIEW"})
            assert pending["status"] == "WAITING_APPROVAL"
            # Expiry while connected, followed by a fresh token and an existing cursor.
            short = headers(owner, ttl=4)
            with clients[1].stream("GET", path+"/events", headers=short) as stream:
                assert stream.status_code == 200
                events = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
            assert events[-1]["data"]["status"] == "WAITING_APPROVAL"
            assert clients[2].get(path, headers=short).status_code == 401
            with clients[2].stream("GET", path+"/events", headers=headers(owner)) as stream:
                frames = stream.iter_lines()
                assert next(line for line in frames if line.startswith("data: "))
                repo.set_device_permission(owner, "SIM-002")
                list(frames)
            assert clients[2].get(path+"/events", headers=headers(owner)).status_code == 403
            repo.set_device_permission(owner, "SIM-002", can_read=True)
            # Use the worker metrics to identify the process that completed the first segment.
            finished = [c.get("/metrics", headers=headers(admin)).json()["tasks_finished"] for c in clients]
            first = finished.index(1)
            stops[first].set()
            workers[first].join(12)
            assert workers[first].exitcode == 0
            others = [client for index, client in enumerate(clients) if index != first]
            # Pause the dedicated Redis server, preserving PostgreSQL and the running API.
            with redis.Redis.from_url(REDIS, socket_timeout=2) as fault:
                assert fault.execute_command("CLIENT", "PAUSE", 6000, "ALL")
            blocked = others[0].post("/tasks", headers={**headers(owner), "Idempotency-Key": "redis-fault"},
                                     json={**request, "thread_id": "redis-fault"})
            assert blocked.status_code == 503
            assert others[1].get("/health/ready").json()["status"] == "degraded"
            assert others[1].get("/health/live").status_code == 200
            assert others[2].get(path, headers=headers(owner)).status_code == 200
            from sqlalchemy import text
            with repo.session() as session:
                assert session.execute(text("SELECT count(*) FROM agent_tasks WHERE thread_id='redis-fault'")).scalar_one() == 0
            url = path + "/approvals/" + pending["approval_id"]
            assert others[0].post(url, headers=headers(reviewer), json={"decision": "approve"}).status_code == 202
            with others[1].stream("GET", path+"/events",
                                  headers={**headers(owner), "Last-Event-ID": str(events[-1]["event_id"])}) as stream:
                resumed = [json.loads(line[6:]) for line in stream.iter_lines() if line.startswith("data: ")]
            assert resumed[-1]["data"]["status"] == "SUCCEEDED"
            assert repo.get(owner, task_id)["worker"] != pending["worker"]
            assert resumed[0]["event_id"] > events[-1]["event_id"]
            deadline = time.monotonic() + 10
            while others[0].get("/health/ready").json()["status"] != "ready":
                assert time.monotonic() < deadline
                time.sleep(0.1)
            for n in range(9):
                response = others[n % len(others)].post("/tasks", headers=request_headers, json=request)
                assert response.status_code == 202 and response.json()["task_id"] == task_id
            assert others[0].post("/tasks", headers=request_headers, json=request).status_code == 429
        finally:
            for stop in stops:
                stop.set()
            for worker in workers:
                worker.join(12)
                if worker.is_alive():
                    worker.terminate()
                    worker.join(5)
            repo.engine.dispose()
        assert [worker.exitcode for worker in workers] == [0] * 4

@pytest.mark.parametrize("scenario", ["wrong_device", "extra_fields", "revoked_during_model", "effect_mismatch"])
@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
def test_rejected_model_tool_does_not_execute_or_create_ledger(postgres, scenario):
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Runtime, Control
    from stm32_diagnostic_agent.tools.registry import ToolRegistry
    from stm32_diagnostic_agent.workflow import build_agent_workflow

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    calls = []

    @tool
    def read_voltage(device_id: str) -> str:
        """Test reader that must remain uncalled."""
        calls.append(device_id)
        return "unexpected"

    class Model:
        def invoke(self, *args, **kwargs):
            params = {"device_id": "SIM-002"}
            if scenario == "wrong_device":
                params["device_id"] = "SIM-001"
            elif scenario == "extra_fields":
                params["role"] = "admin"
            elif scenario == "revoked_during_model":
                repo.set_device_permission("owner", "SIM-002")
            return AIMessage(content="", tool_calls=[{"id": "denied", "name": "read_voltage", "args": params}])

    def factory(saver):
        registry = ToolRegistry()
        registry.register(read_voltage)
        return build_agent_workflow(Model(), registry, checkpointer=saver)

    try:
        repo.upsert_user("owner", "viewer")
        repo.set_device_permission("owner", "SIM-002", can_read=True)
        repo.submit("owner", "denied", "one", "measure", device_id="SIM-002")
        job = repo.claim("worker", 30)
        runtime = Runtime(repo, dsn, factory)
        control = Control(repo, job)
        if scenario == "effect_mismatch":
            control.side_effect_tools = frozenset({"read_voltage"})
        runtime._execute(control)
        assert not calls
        with repo.session() as session:
            assert session.execute(text("SELECT count(*) FROM agent_tool_executions")).scalar_one() == 0
    finally:
        repo.engine.dispose()

@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
def test_cached_tool_result_rechecks_current_grant(postgres):
    from types import SimpleNamespace
    from langchain_core.messages import ToolMessage
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Control

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    calls = []
    try:
        repo.upsert_user("owner", "viewer")
        repo.set_device_permission("owner", "SIM-002", can_read=True)
        repo.submit("owner", "cache", "one", "measure", device_id="SIM-002")
        job = repo.claim("cache-worker", 30)
        control = Control(repo, job)
        request = SimpleNamespace(
            tool_call={"name": "read_voltage", "id": "read", "args": {"device_id": "SIM-002"}},
            runtime=SimpleNamespace(context=SimpleNamespace(tool_call_count=0)),
        )

        def execute(_):
            calls.append(True)
            return ToolMessage(content="restricted reading", tool_call_id="read", name="read_voltage")

        assert control.tool(request, execute).content == "restricted reading"
        repo.set_device_permission("owner", "SIM-002")
        rejected = control.tool(request, execute)
        assert rejected.status == "error" and "restricted reading" not in rejected.content
        assert calls == [True]
        with repo.session() as session:
            assert session.execute(text("SELECT status FROM agent_tool_executions")).scalars().all() == ["RECORDED"]
    finally:
        repo.engine.dispose()


def _kill_effect_worker(dsn, started):
    import time
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Runtime
    from stm32_diagnostic_agent.tools.registry import ToolRegistry
    from stm32_diagnostic_agent.workflow import build_agent_workflow

    @tool
    def simulate_write(device_id: str, value: str) -> str:
        """Simulate an external effect and wait before acknowledging."""
        started.set()
        time.sleep(60)
        return "done"

    class Model:
        def invoke(self, *args, **kwargs):
            return AIMessage(content="", tool_calls=[{"name": "simulate_write", "id": "write-1",
                                                       "args": {"device_id": "SIM-002", "value": "x"}}])

    def factory(saver):
        tools = ToolRegistry()
        tools.register(simulate_write)
        return build_agent_workflow(Model(), tools, checkpointer=saver,
                                    approval_tools=frozenset({"simulate_write"}))

    repo = Repository(dsn, secure_mode=True)
    runtime = Runtime(repo, dsn, factory, slots=1, poll=0.05, heartbeat=0.2, lease=2,
                      test_write_tools=frozenset({"simulate_write"}))
    runtime.start()
    while True:
        time.sleep(1)


@pytest.mark.skipif(not DSN or not REDIS, reason="PostgreSQL and Redis required")
def test_secure_worker_kill_unknown_operation_and_sse(postgres):
    import multiprocessing as mp
    import time
    from fastapi.testclient import TestClient
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.api import create_app
    from stm32_diagnostic_agent.tasks.auth import build_jwt_dependency, issue_jwt
    from stm32_diagnostic_agent.tasks.checkpoints import open_saver
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Runtime
    from tests.test_long_tasks import workflow, wait_for
    from tests.test_task_security import SETTINGS

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    repo.upsert_user("owner", "engineer")
    repo.upsert_user("reviewer", "approver")
    repo.set_device_permission("owner", "SIM-002", can_read=True, can_write=True)
    repo.set_device_permission("reviewer", "SIM-002", can_approve=True)
    task = repo.submit("owner", "crash-test", "one", "simulate", device_id="SIM-002")
    ctx = mp.get_context("spawn")
    entered = ctx.Event()
    process = ctx.Process(target=_kill_effect_worker, args=(dsn, entered))
    process.start()
    try:
        pending = wait_for(lambda: repo.get("owner", task["id"]), {"WAITING_APPROVAL"})
        repo.request("reviewer", task["id"], approval_id=pending["approval_id"], decision="approve")
        assert entered.wait(20)
        job = repo.get("owner", task["id"])
        assert job["status"] == "RUNNING" and job["trace"] != pending["trace"]
        with repo.session() as s:
            assert s.execute(text("SELECT status FROM agent_tool_executions")).scalar_one() == "IN_FLIGHT"
        process.terminate()
        process.join(10)
        assert process.exitcode != 0
        time.sleep(2.2)
        repo.expire()
        Runtime(repo, dsn, workflow)._reconcile_one()
        state = repo.get("owner", task["id"])
        assert state["status"] == "NEEDS_REVIEW"
        with repo.session() as s:
            assert s.execute(text("SELECT status FROM agent_tool_executions")).scalar_one() == "UNKNOWN"
            assert tuple(s.execute(text("SELECT decision,consumed FROM agent_approvals")).one()) == ("approve", 1)
        assert repo.claim("replacement", 30) is None
        assert repo.renew(job, 30) is None
        with open_saver(dsn, job) as saver:
            from langgraph.checkpoint.base import empty_checkpoint
            import psycopg
            with pytest.raises(psycopg.errors.ObjectNotInPrerequisiteState):
                saver.put({"configurable": {"thread_id": "crash-test", "checkpoint_ns": ""}},
                          empty_checkpoint(), {"source": "input", "step": -1, "parents": {}}, {})
        headers = {"Authorization": "Bearer " + issue_jwt("owner", SETTINGS)}
        with TestClient(create_app(dsn, build_jwt_dependency(SETTINGS), workflow, redis_url=REDIS)) as client:
            assert client.get(f"/tasks/{task['id']}", headers=headers).json()["status"] == "NEEDS_REVIEW"
            with client.stream("GET", f"/tasks/{task['id']}/events", headers=headers) as response:
                assert response.status_code == 200
                next(response.iter_lines())
    finally:
        if process.is_alive():
            process.terminate()
            process.join(5)
        repo.engine.dispose()


@pytest.mark.skipif(not DSN or not REDIS, reason="PostgreSQL and Redis required")
def test_actual_secure_factory_four_worker_smoke(postgres, monkeypatch, tmp_path):
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    import re
    import signal
    import subprocess
    import sys
    import time
    from tests.test_task_security import SETTINGS
    from stm32_diagnostic_agent.tasks.memory_store import initialize_memory_store

    _, dsn = postgres
    initialize_memory_store(dsn)
    repo = __import__("stm32_diagnostic_agent.tasks.database", fromlist=["Repository"]).Repository(dsn, secure_mode=True)
    repo.upsert_user("smoke", "viewer")
    repo.set_device_permission("smoke", "SIM-002", can_read=True)
    with socket.socket() as reserved:
        reserved.bind(("127.0.0.1", 0))
        port = reserved.getsockname()[1]
    address = ("127.0.0.1", port)

    def connect(sock, target):
        assert target == address
        return ORIGINAL_CONNECT(sock, target)

    monkeypatch.setattr(socket.socket, "connect", connect)
    env = os.environ.copy()
    env.update(STM32_TASK_DSN=dsn, STM32_TASK_REDIS_URL=REDIS, STM32_TASK_JWT_SECRET=SETTINGS.secret,
               STM32_TASK_JWT_ISSUER=SETTINGS.issuer, STM32_TASK_JWT_AUDIENCE=SETTINGS.audience,
               STM32_TASK_MEMORY="1")
    try:
        for cycle in range(2):
            log_name = f"uvicorn-{cycle}.log"
            log = (tmp_path / log_name).open("w", encoding="utf8")
            process = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "stm32_diagnostic_agent.tasks.api:create_secure_app",
                 "--factory", "--host", address[0], "--port", str(port), "--workers", "4", "--log-level", "info"],
                stdout=log, stderr=subprocess.STDOUT, env=env,
                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0,
                start_new_session=os.name != "nt",
            )
            try:
                worker_ids = set()
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    output = (tmp_path / log_name).read_text(encoding="utf8", errors="replace")
                    worker_ids = set(re.findall(r"Started server process \[(\d+)\]", output))
                    if len(worker_ids) == 4 and output.count("Application startup complete") >= 4:
                        break
                    time.sleep(0.1)
                else:
                    pytest.fail("four workers did not start")
                assert len(worker_ids) == 4
                from stm32_diagnostic_agent.tasks.auth import JWTSettings, issue_jwt
                settings = JWTSettings(SETTINGS.secret, SETTINGS.issuer, SETTINGS.audience)
                with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as client:
                    assert client.get("/health/live").status_code == 200
                    assert client.get("/health/ready").json()["status"] == "ready"
                    assert client.get("/tasks/missing").status_code == 401
                    assert client.get("/tasks/missing", headers={"Authorization": "Bearer " + issue_jwt("smoke", settings)}).status_code == 404
                    with ThreadPoolExecutor(max_workers=8) as pool:
                        assert list(pool.map(lambda _: client.get("/health/ready").status_code, range(24))) == [200] * 24
            finally:
                previous = signal.signal(signal.SIGBREAK, signal.SIG_IGN) if os.name == "nt" else None
                try:
                    if process.poll() is None:
                        process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGTERM)
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    if os.name == "nt":
                        subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"],
                                       capture_output=True, check=False)
                    else:
                        os.killpg(process.pid, signal.SIGKILL)
                    process.wait(timeout=5)
                    raise
                finally:
                    if os.name == "nt":
                        signal.signal(signal.SIGBREAK, previous)
                    log.close()
            assert process.returncode == 0
            assert (tmp_path / log_name).read_text(encoding="utf8", errors="replace").count("Finished server process") >= 4
    finally:
        repo.engine.dispose()
