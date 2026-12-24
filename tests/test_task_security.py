"""Security mode request and execution tests."""
import os
import time
from uuid import uuid4

import pytest

pytest.importorskip("jwt")
pytest.importorskip("redis")
from stm32_diagnostic_agent.tasks.auth import JWTSettings, decode_jwt, issue_jwt
from stm32_diagnostic_agent.tasks.policy import validate_tool_call
from tests.test_long_tasks import DSN, postgres
from tests.test_task_rate_limit import allow_redis

SETTINGS = JWTSettings("test-signing-secret-" * 3, "testing", "stm32")


def test_jwt_valid_expired_and_tampered():
    from jwt.exceptions import InvalidTokenError

    token = issue_jwt("alice", SETTINGS, now=time.time(), ttl_seconds=60, extra_claims={"role": "admin"})
    assert decode_jwt(token, SETTINGS, now=time.time()).user_id == "alice"
    with pytest.raises(InvalidTokenError):
        decode_jwt(issue_jwt("alice", SETTINGS, now=time.time()-100, ttl_seconds=5), SETTINGS)
    parts = token.split(".")
    parts[-1] = ("B" if parts[-1].startswith("A") else "A") + parts[-1][1:]
    with pytest.raises(InvalidTokenError):
        decode_jwt(".".join(parts), SETTINGS, now=time.time())


@pytest.mark.parametrize(("name", "args"), [
    ("read_voltage", {"device_id": "SIM-001"}),
    ("read_voltage", {"device_id": "SIM-002", "role": "admin"}),
    ("get_device_id", {"device_name": "控制板 B"}),
    ("mcp_device__made_up", {"device_id": "SIM-002"}),
])
def test_tool_policy_denies_out_of_scope(name, args):
    assert not validate_tool_call(name, args, task_device_id="SIM-002").allowed


@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
def test_secure_and_local_workers_have_distinct_claims(postgres):
    from stm32_diagnostic_agent.tasks.database import Repository, TaskError

    local, dsn = postgres
    secure = Repository(dsn, secure_mode=True)
    try:
        secure.upsert_user("alice", "viewer")
        secure.set_device_permission("alice", "SIM-002", can_read=True)
        first = secure.submit("alice", "secure", "one", "measure", device_id="SIM-002")
        with pytest.raises(TaskError):
            local.get("alice", first["id"])
        assert local.claim("local", 30) is None
        assert secure.claim("secure", 30)["id"] == first["id"]
        legacy = local.submit("alice", "old", "two", "measure")
        assert secure.claim("secure", 30) is None
        assert local.claim("local", 30)["id"] == legacy["id"]
        with pytest.raises(TaskError):
            secure.submit("alice", "wrong", "three", "measure", device_id="SIM-001")
    finally:
        secure.engine.dispose()


@pytest.mark.skipif(not DSN or not os.getenv("STM32_TASK_TEST_REDIS"), reason="PostgreSQL and Redis required")
def test_secure_http_approval_and_events(postgres, allow_redis):
    from fastapi.testclient import TestClient
    from stm32_diagnostic_agent.tasks.api import create_app
    from stm32_diagnostic_agent.tasks.auth import build_jwt_dependency
    from stm32_diagnostic_agent.tasks.database import Repository
    from tests.test_long_tasks import wait_for, workflow

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    owner, reviewer = uuid4().hex, uuid4().hex
    try:
        for user, role in ((owner, "viewer"), (reviewer, "approver")):
            repo.upsert_user(user, role)
            repo.set_device_permission(user, "SIM-002", can_read=True, can_approve=True)
        owner_header = {"Authorization": "Bearer " + issue_jwt(owner, SETTINGS, extra_claims={"role": "admin"})}
        reviewer_header = {"Authorization": "Bearer " + issue_jwt(reviewer, SETTINGS)}
        app = create_app(dsn, build_jwt_dependency(SETTINGS), workflow,
                         redis_url=os.environ["STM32_TASK_TEST_REDIS"])
        with TestClient(app) as client:
            assert client.get("/tasks/missing").status_code == 401
            response = client.post("/tasks", headers={**owner_header, "Idempotency-Key": "one"},
                                   json={"thread_id": "secure-http", "device_id": "SIM-002", "query": "measure"})
            assert response.status_code == 202, response.text
            task_id = response.json()["task_id"]
            task = wait_for(lambda: repo.get(owner, task_id), {"WAITING_APPROVAL", "FAILED", "NEEDS_REVIEW"})
            assert task["status"] == "WAITING_APPROVAL", task["error"]
            base = f"/tasks/{task_id}"
            approval = f"{base}/approvals/{task['approval_id']}"
            assert client.get(base, headers=reviewer_header).status_code == 404
            assert client.get(base + "/events", headers=reviewer_header).status_code == 404
            assert client.post(approval, headers=owner_header, json={"decision": "approve"}).status_code == 403
            assert client.get(approval, headers=reviewer_header).status_code == 200
            assert client.post(approval, headers=reviewer_header, json={"decision": "approve"}).status_code == 202
            done = wait_for(lambda: repo.get(owner, task_id), {"SUCCEEDED", "FAILED", "NEEDS_REVIEW"})
            assert done["status"] == "SUCCEEDED", done["error"]
            response = client.get(base + "/events", headers=owner_header)
            assert response.status_code == 200 and "SUCCEEDED" in response.text
            assert owner_header["Authorization"] not in response.text
            for _ in range(9):
                replay = client.post("/tasks", headers={**owner_header, "Idempotency-Key": "one"},
                                     json={"thread_id": "secure-http", "device_id": "SIM-002", "query": "measure"})
                assert replay.status_code == 202 and replay.json()["task_id"] == task_id
            limited = client.post("/tasks", headers={**owner_header, "Idempotency-Key": "one"},
                                  json={"thread_id": "secure-http", "device_id": "SIM-002", "query": "measure"})
            assert limited.status_code == 429 and int(limited.headers["Retry-After"]) > 0
            repo.set_device_permission(owner, "SIM-002")
            assert client.get(base + "/events", headers=owner_header).status_code == 403
            assert client.get(base, headers=owner_header).status_code == 403
            assert client.post(base + "/cancel", headers=owner_header).status_code == 202
    finally:
        repo.engine.dispose()

@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
def test_secure_active_and_running_quota(postgres):
    from concurrent.futures import ThreadPoolExecutor
    from stm32_diagnostic_agent.tasks.database import Repository, TaskError

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    try:
        for user in ("a", "b"):
            repo.upsert_user(user, "viewer")
            repo.set_device_permission(user, "SIM-002", can_read=True)

        def submit(n):
            try:
                return repo.submit("a", f"a-{n}", str(n), "measure", device_id="SIM-002")
            except TaskError as error:
                assert str(error) == "active_quota_exceeded"
                return None

        with ThreadPoolExecutor(8) as pool:
            tasks = [task for task in pool.map(submit, range(12)) if task]
        assert len(tasks) == 5
        repo.submit("b", "b-1", "one", "measure", device_id="SIM-002")
        with ThreadPoolExecutor(6) as pool:
            jobs = [job for job in pool.map(lambda n: repo.claim(str(n), 30), range(6)) if job]
        assert sorted(job["owner"] for job in jobs) == ["a", "a", "b"]
    finally:
        repo.engine.dispose()

@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
def test_upgrade_populated_0003_preserves_legacy_events():
    from pathlib import Path
    import psycopg
    from alembic import command
    from alembic.config import Config
    from stm32_diagnostic_agent.tasks.database import Repository, TaskError
    from stm32_diagnostic_agent.tasks.migrate import migrate

    schema = "stm32_security_upgrade_" + uuid4().hex
    dsn = DSN + ("&" if "?" in DSN else "?") + f"options=-csearch_path%3D{schema}"
    config = Config()
    config.set_main_option("script_location", str(Path("src/stm32_diagnostic_agent/tasks/migrations").resolve()))
    config.attributes["dsn"] = dsn
    with psycopg.connect(DSN, autocommit=True) as db:
        db.execute(f'CREATE SCHEMA "{schema}"')
        local, secure = Repository(dsn), Repository(dsn, secure_mode=True)
        try:
            with local.engine.connect() as connection:
                config.attributes["connection"] = connection
                command.upgrade(config, "0003_agent_events")
            with psycopg.connect(dsn, autocommit=True) as writer:
                assert writer.execute("SELECT to_regclass('agent_users')").fetchone()[0] is None
                writer.execute("INSERT INTO agent_sessions(thread_id,owner) VALUES ('legacy','alice')")
                writer.execute("""INSERT INTO agent_tasks(id,thread_id,owner,idem,query,request_hash,status)
                                  VALUES ('old','legacy','alice','old','q','digest','WAITING_APPROVAL')""")
                writer.execute("INSERT INTO agent_events(task_id,kind,data) VALUES ('old','task_created','{}')")
                writer.execute("INSERT INTO agent_approvals(id,task_id,checkpoint_id) VALUES ('old-ap','old','checkpoint')")
            migrate(dsn)
            migrate(dsn)
            assert local.get("alice", "old")["device_id"] is None
            assert local.read_events("alice", "old", 0)[1][0]["kind"] == "task_created"
            with psycopg.connect(dsn) as reader:
                assert reader.execute("SELECT approver_id FROM agent_approvals WHERE id='old-ap'").fetchone() == (None,)
            secure.upsert_user("alice", "viewer")
            secure.set_device_permission("alice", "SIM-002", can_read=True)
            with pytest.raises(TaskError, match="session_device_mismatch"):
                secure.submit("alice", "legacy", "new", "q", device_id="SIM-002")
            assert secure.claim("secure-worker", 30) is None
        finally:
            local.engine.dispose()
            secure.engine.dispose()
            db.execute(f'DROP SCHEMA "{schema}" CASCADE')

@pytest.mark.parametrize("revoked", ["requester", "reviewer", "expired"])
@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
def test_approval_revoked_or_expired_closes_without_execution(postgres, revoked):
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Control, Runtime
    from tests.test_long_tasks import workflow

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    try:
        repo.upsert_user("requester", "viewer")
        repo.set_device_permission("requester", "SIM-002", can_read=True)
        repo.upsert_user("reviewer", "approver")
        repo.set_device_permission("reviewer", "SIM-002", can_approve=True)
        task = repo.submit("requester", "revoked", "one", "measure", device_id="SIM-002")
        runtime = Runtime(repo, dsn, workflow)
        job = repo.claim("worker-1", 30)
        pending = runtime._execute(Control(repo, job))
        assert pending[0] == "WAITING_APPROVAL"
        runtime._finish(job, pending)
        repo.request("reviewer", task["id"], approval_id=pending[1]["approval_id"], decision="approve")
        if revoked == "expired":
            with repo.session.begin() as s:
                s.execute(text("UPDATE agent_approvals SET expires_at=clock_timestamp()-interval '1 second'"))
        else:
            repo.set_device_permission(revoked, "SIM-002")
        job = repo.claim("worker-2", 30)
        outcome = runtime._execute(Control(repo, job))
        assert outcome[0] == "CANCELLED"
        runtime._finish(job, outcome)
        with repo.session() as s:
            assert s.execute(text("SELECT count(*) FROM agent_tool_executions")).scalar_one() == 0
            assert tuple(s.execute(text("SELECT decision,consumed FROM agent_approvals")).one()) == ("approve", 1)
    finally:
        repo.engine.dispose()

@pytest.mark.skipif(not DSN, reason="PostgreSQL required")
@pytest.mark.parametrize("mutation", ["argument", "call_id", "tool_name", "summary", "valid", "unprotected"])
def test_approved_batch_fault_injection(postgres, monkeypatch, mutation):
    from copy import deepcopy
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from sqlalchemy import text
    from stm32_diagnostic_agent.tasks.database import Repository
    from stm32_diagnostic_agent.tasks.runtime import Control, Runtime
    from stm32_diagnostic_agent.tools.registry import ToolRegistry
    from stm32_diagnostic_agent.workflow import build_agent_workflow

    _, dsn = postgres
    repo = Repository(dsn, secure_mode=True)
    calls = []

    @tool
    def read_voltage(device_id: str) -> str:
        """Read simulated voltage."""
        calls.append(("voltage", device_id))
        return "simulated"

    @tool
    def read_temperature(device_id: str) -> str:
        """Read simulated temperature."""
        calls.append(("temperature", device_id))
        return "simulated"

    class Model:
        def invoke(self, messages, **kwargs):
            if messages[-1].type == "tool":
                if mutation == "unprotected" and messages[-1].name == "read_voltage":
                    return AIMessage(content="", tool_calls=[{"name": "read_temperature", "id": "later-id",
                                                               "args": {"device_id": "SIM-002"}}])
                return AIMessage(content="done")
            return AIMessage(content="", tool_calls=[{"name": "read_voltage", "id": "approved-id",
                                                       "args": {"device_id": "SIM-002"}}])

    def workflow(saver):
        registry = ToolRegistry()
        registry.register(read_voltage)
        registry.register(read_temperature)
        return build_agent_workflow(Model(), registry, checkpointer=saver, approval_tools=frozenset({"read_voltage"}))

    try:
        repo.upsert_user("owner", "viewer")
        repo.upsert_user("reviewer", "approver")
        repo.set_device_permission("owner", "SIM-002", can_read=True)
        repo.set_device_permission("reviewer", "SIM-002", can_approve=True)
        task = repo.submit("owner", "fault-injection", "one", "measure", device_id="SIM-002")
        runtime = Runtime(repo, dsn, workflow)
        job = repo.claim("first", 30)
        outcome = runtime._execute(Control(repo, job))
        assert outcome[0] == "WAITING_APPROVAL"
        runtime._finish(job, outcome)
        repo.request("reviewer", task["id"], approval_id=outcome[1]["approval_id"], decision="approve")
        job = repo.claim("second", 30)
        original = Control.tool

        def inject(self, request, execute):
            if mutation in ("argument", "call_id", "tool_name"):
                changed = deepcopy(request.tool_call)
                if mutation == "argument":
                    changed["args"]["device_id"] = "SIM-001"
                elif mutation == "call_id":
                    changed["id"] = "changed"
                else:
                    changed["name"] = "read_temperature"
                request = request.override(tool_call=changed)
            elif mutation == "summary":
                with repo.session.begin() as s:
                    s.execute(text("UPDATE agent_approvals SET summary=jsonb_set(summary, '{call_fingerprints}', '[]')"))
            return original(self, request, execute)

        if mutation not in ("valid", "unprotected"):
            monkeypatch.setattr(Control, "tool", inject)
        outcome = runtime._execute(Control(repo, job))
        runtime._finish(job, outcome)
        with repo.session() as s:
            approval = s.execute(text("SELECT decision,consumed FROM agent_approvals")).one()
            count = s.execute(text("SELECT count(*) FROM agent_tool_executions")).scalar_one()
        assert tuple(approval) == ("approve", 1)
        expected_status = "SUCCEEDED" if mutation in {"valid", "unprotected"} else "NEEDS_REVIEW"
        assert repo.get("owner", task["id"])["status"] == expected_status
        if mutation == "unprotected":
            assert calls == [("voltage", "SIM-002"), ("temperature", "SIM-002")] and count == 2
        elif mutation == "valid":
            assert calls == [("voltage", "SIM-002")] and count == 1
        else:
            assert calls == [] and count == 0
    finally:
        repo.engine.dispose()
