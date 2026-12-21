
"""PostgreSQL schema and transactional task operations."""
from hashlib import sha256
import json
from uuid import uuid4

from sqlalchemy import (
    BigInteger, CheckConstraint, Column, ForeignKey, Index, Integer, MetaData, Table, Text,
    TIMESTAMP, UniqueConstraint, create_engine, text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import registry, sessionmaker

metadata = MetaData()
mapper = registry(metadata=metadata)


def table(name, *columns):
    return Table("agent_" + name, metadata, *columns)


sessions = table("sessions", Column("thread_id", Text, primary_key=True),
                 Column("owner", Text, nullable=False), Column("token", BigInteger, nullable=False, server_default="0"),
                 Column("frozen", Integer, nullable=False, server_default="0"))
tasks = table(
    "tasks", Column("id", Text, primary_key=True), Column("thread_id", ForeignKey(sessions.c.thread_id), nullable=False),
    Column("owner", Text, nullable=False), Column("idem", Text, nullable=False),
    Column("request_hash", Text, nullable=False),
    Column("query", Text, nullable=False), Column("status", Text, nullable=False),
    Column("action", Text, nullable=False, server_default="INVOKE"), Column("worker", Text),
    Column("token", BigInteger), Column("trace", Text), Column("lease", TIMESTAMP(timezone=True)),
    Column("heartbeat", TIMESTAMP(timezone=True)), Column("ready", TIMESTAMP(timezone=True), nullable=False,
                                                        server_default=text("clock_timestamp()")),
    Column("cancel", Integer, nullable=False, server_default="0"), Column("result", JSONB),
    Column("error", Text), Column("approval_id", Text),
    UniqueConstraint("owner", "idem"),
    CheckConstraint("status IN ('QUEUED','RUNNING','WAITING_APPROVAL','NEEDS_REVIEW',"
                    "'SUCCEEDED','FAILED','CANCELLED','TIMED_OUT')"),
    CheckConstraint("action IN ('INVOKE','RESUME','CLOSE_APPROVAL')"),
)
TERMINAL = "'SUCCEEDED','FAILED','CANCELLED','TIMED_OUT'"
Index("one_active_task_per_thread", tasks.c.thread_id, unique=True,
      postgresql_where=text(f"status NOT IN ({TERMINAL})"))
Index("task_dispatch", tasks.c.status, tasks.c.ready)
Index("task_expiry", tasks.c.status, tasks.c.lease)
attempts = table(
    "attempts", Column("trace", Text, primary_key=True), Column("task_id", ForeignKey(tasks.c.id), nullable=False),
    Column("worker", Text, nullable=False), Column("token", BigInteger, nullable=False),
    Column("phase", Text, nullable=False, server_default="CLAIMED"),
    Column("started", TIMESTAMP(timezone=True), nullable=False, server_default=text("clock_timestamp()")),
    Column("finished", TIMESTAMP(timezone=True)),
)
approvals = table(
    "approvals", Column("id", Text, primary_key=True), Column("task_id", ForeignKey(tasks.c.id), nullable=False),
    Column("checkpoint_id", Text, nullable=False), Column("decision", Text),
    Column("consumed", Integer, nullable=False, server_default="0"),
)
operations = table(
    "tool_executions", Column("id", Text, primary_key=True),
    Column("task_id", ForeignKey(tasks.c.id), nullable=False),
    Column("name", Text, nullable=False), Column("status", Text, nullable=False),
    Column("result", JSONB), Column("token", BigInteger, nullable=False),
    Column("side_effect", Integer, nullable=False),
)
# Mapped records also expose the tables used for explicit conditional SQL.
class AgentSession:
    """Conversation ownership and fencing sequence."""


class AgentTask:
    """Persisted diagnostic request."""


class AgentAttempt:
    """Worker execution segment."""


class AgentApproval:
    """Decision tied to a specific interrupt checkpoint."""


class AgentToolExecution:
    """Durable tool reservation and outcome."""


mapper.map_imperatively(AgentSession, sessions)
mapper.map_imperatively(AgentTask, tasks)
mapper.map_imperatively(AgentAttempt, attempts)
mapper.map_imperatively(AgentApproval, approvals)
mapper.map_imperatively(AgentToolExecution, operations)


class TaskError(ValueError):
    """Public task error code."""


class OwnershipLost(RuntimeError):
    """The execution can no longer mutate its task."""


FENCE = "id=:id AND worker=:worker AND token=:token AND trace=:trace AND status='RUNNING'"


def row(session, statement, params):
    found = session.execute(text(statement), params).mappings().first()
    return dict(found) if found else None


class Repository:
    def __init__(self, dsn):
        self.engine = create_engine(dsn.replace("postgresql://", "postgresql+psycopg://", 1),
                                    pool_pre_ping=True, pool_size=5, max_overflow=5,
                                    pool_timeout=5,
                                    connect_args={"connect_timeout": 5, "options": self._connection_options(dsn)})
        self.session = sessionmaker(self.engine)

    @staticmethod
    def _connection_options(dsn):
        from psycopg.conninfo import conninfo_to_dict

        options = conninfo_to_dict(dsn).get("options", "")
        return f"{options} -c lock_timeout=1500ms -c statement_timeout=5000ms"

    def submit(self, owner, thread_id, idem, query):
        digest = sha256(json.dumps([thread_id, query], ensure_ascii=False).encode()).hexdigest()
        data = dict(owner=owner, thread_id=thread_id, idem=idem, query=query, id=uuid4().hex, digest=digest)
        with self.session.begin() as s:
            # Serialize repeated idempotency keys even when they target different threads.
            s.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 1))"),
                      {"key": f"{len(owner)}:{owner}{idem}"})
            prior = row(s, "SELECT * FROM agent_tasks WHERE owner=:owner AND idem=:idem", data)
            if prior:
                if prior["request_hash"] != digest:
                    raise TaskError("idempotency_conflict")
                return prior
            s.execute(text("""INSERT INTO agent_sessions(thread_id,owner) VALUES (:thread_id,:owner)
                              ON CONFLICT DO NOTHING"""), data)
            account = row(s, "SELECT owner,frozen FROM agent_sessions WHERE thread_id=:thread_id FOR UPDATE", data)
            if account["owner"] != owner:
                raise TaskError("not_found")
            if account["frozen"]:
                raise TaskError("thread_frozen")
            if row(s, f"SELECT id FROM agent_tasks WHERE thread_id=:thread_id AND status NOT IN ({TERMINAL})", data):
                raise TaskError("thread_busy")
            return row(s, """INSERT INTO agent_tasks(id,thread_id,owner,idem,query,request_hash,status)
                             VALUES (:id,:thread_id,:owner,:idem,:query,:digest,'QUEUED') RETURNING *""", data)

    def get(self, owner, task_id):
        with self.session() as s:
            found = row(s, "SELECT * FROM agent_tasks WHERE id=:id AND owner=:owner",
                        dict(id=task_id, owner=owner))
            if not found:
                raise TaskError("not_found")
            return found

    def request(self, owner, task_id, *, approval_id=None, decision=None):
        data = dict(owner=owner, id=task_id, approval=approval_id, decision=decision)
        with self.session.begin() as s:
            task = row(s, "SELECT * FROM agent_tasks WHERE id=:id AND owner=:owner FOR UPDATE", data)
            if not task:
                raise TaskError("not_found")
            if approval_id is not None:
                if task["status"] != "WAITING_APPROVAL" or task["approval_id"] != approval_id:
                    raise TaskError("approval_not_pending")
                if not row(s, """UPDATE agent_approvals SET decision=:decision
                                  WHERE id=:approval AND task_id=:id AND decision IS NULL RETURNING id""", data):
                    raise TaskError("approval_not_pending")
                action, status = "RESUME", "QUEUED"
            elif task["status"] == "WAITING_APPROVAL":
                action, status = "CLOSE_APPROVAL", "QUEUED"
            elif task["status"] == "QUEUED":
                if task["action"] == "CLOSE_APPROVAL":
                    return task
                action, status = ("CLOSE_APPROVAL", "QUEUED") if task["action"] == "RESUME" else ("INVOKE", "CANCELLED")
            elif task["status"] == "RUNNING":
                action, status = task["action"], "RUNNING"
            else:
                return task
            return row(s, """UPDATE agent_tasks SET action=:action,status=:status,
                             cancel=:cancel WHERE id=:id RETURNING *""",
                       {**data, "action": action, "status": status, "cancel": int(approval_id is None)})

    def claim(self, worker, lease):
        with self.session.begin() as s:
            job = row(s, """SELECT * FROM agent_tasks WHERE status='QUEUED' AND ready<=clock_timestamp()
                            ORDER BY ready,id LIMIT 1 FOR UPDATE SKIP LOCKED""", {})
            if not job:
                return None
            token = row(s, """UPDATE agent_sessions SET token=token+1 WHERE thread_id=:thread_id
                              RETURNING token""", job)["token"]
            data = {**job, "token": token, "trace": uuid4().hex, "worker": worker, "seconds": lease}
            s.execute(text("""INSERT INTO agent_attempts(trace,task_id,worker,token)
                              VALUES (:trace,:id,:worker,:token)"""), data)
            return row(s, """UPDATE agent_tasks SET worker=:worker,token=:token,trace=:trace,status='RUNNING',
                              heartbeat=clock_timestamp(),lease=clock_timestamp()+make_interval(secs=>:seconds)
                              WHERE id=:id RETURNING *""", data)

    def guard(self, session, job):
        found = row(session, f"SELECT * FROM agent_tasks WHERE {FENCE} FOR UPDATE", job)
        if found is None or not session.execute(
            text("SELECT CAST(:lease AS timestamptz) > clock_timestamp()"), found
        ).scalar_one():
            raise OwnershipLost()
        return found

    def renew(self, job, lease):
        with self.session.begin() as s:
            try:
                self.guard(s, job)
            except OwnershipLost:
                return None
            return row(s, f"""UPDATE agent_tasks SET heartbeat=clock_timestamp(),
                              lease=clock_timestamp()+make_interval(secs=>:seconds)
                              WHERE {FENCE} RETURNING cancel""", {**job, "seconds": lease})

    def expire(self):
        with self.session.begin() as s:
            job = row(s, """SELECT * FROM agent_tasks WHERE status='RUNNING' AND lease<=clock_timestamp()
                            ORDER BY lease LIMIT 1 FOR UPDATE SKIP LOCKED""", {})
            if not job:
                return
            # A fresh READ COMMITTED snapshot after acquiring the task lock is
            # required: STARTED changes the attempt row, not the locked task.
            attempt = row(s, "SELECT phase FROM agent_attempts WHERE trace=:trace", job)
            # Only attempts with a committed pre-start marker may be safely queued again.
            status = "NEEDS_REVIEW"
            action = job["action"]
            if attempt and attempt["phase"] == "CLAIMED":
                status = "CANCELLED" if job["cancel"] and job["action"] == "INVOKE" else "QUEUED"
                if job["cancel"] and action == "RESUME":
                    action = "CLOSE_APPROVAL"
            s.execute(text("""UPDATE agent_tool_executions SET status='UNKNOWN'
                              WHERE task_id=:id AND status='IN_FLIGHT'"""), job)
            s.execute(text("""UPDATE agent_tasks SET status=:status,action=:action,error='lease_expired',lease=NULL
                              WHERE id=:id"""), {**job, "status": status, "action": action})
            s.execute(text("""UPDATE agent_attempts SET finished=clock_timestamp() WHERE trace=:trace"""), job)
