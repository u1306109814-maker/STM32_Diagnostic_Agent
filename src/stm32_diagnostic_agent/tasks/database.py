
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

from stm32_diagnostic_agent.tasks.events import BUSINESS_STATUSES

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
            created = row(s, """INSERT INTO agent_tasks(id,thread_id,owner,idem,query,request_hash,status)
                             VALUES (:id,:thread_id,:owner,:idem,:query,:digest,'QUEUED') RETURNING *""", data)
            self.append_business_event(s, created["id"], "task_created", {"status": "QUEUED"})
            return created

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
                if decision not in ("approve", "reject"):
                    raise TaskError("invalid_approval_decision")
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
            updated = row(s, """UPDATE agent_tasks SET action=:action,status=:status,
                             cancel=:cancel WHERE id=:id RETURNING *""",
                       {**data, "action": action, "status": status, "cancel": int(approval_id is None)})
            if approval_id is not None:
                self.append_business_event(s, task_id, "approval_decided", {"decision": decision})
            elif not task["cancel"]:
                self.append_business_event(s, task_id, "cancel_requested", {})
            self.append_status_change(s, task, status)
            return updated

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
            claimed = row(s, """UPDATE agent_tasks SET worker=:worker,token=:token,trace=:trace,status='RUNNING',
                              heartbeat=clock_timestamp(),lease=clock_timestamp()+make_interval(secs=>:seconds)
                              WHERE id=:id RETURNING *""", data)
            self.append_status_change(s, job, "RUNNING")
            return claimed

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
            self.append_status_change(s, job, status)

    @staticmethod
    def append_business_event(session, task_id, kind, data):
        """Append after the caller locks or inserts the task in this transaction."""
        if kind in ("task_created", "task_status_changed"):
            valid = data.keys() == {"status"} and data["status"] in BUSINESS_STATUSES
        elif kind == "approval_decided":
            valid = data.keys() == {"decision"} and data["decision"] in ("approve", "reject")
        else:
            valid = kind == "cancel_requested" and not data
        if not valid:
            raise ValueError("invalid business event")
        session.execute(text("""INSERT INTO agent_events(task_id,kind,data)
                             VALUES (:id,:kind,CAST(:data AS jsonb))"""),
                        {"id": task_id, "kind": kind, "data": json.dumps(data)})

    def append_status_change(self, session, task, status):
        if task["status"] != status:
            self.append_business_event(session, task["id"], "task_status_changed", {"status": status})

    def append_progress(self, job, kind, sequence, data):
        with self.session.begin() as s:
            self.guard(s, job)
            s.execute(text("""INSERT INTO agent_events(task_id,trace_id,sequence,kind,data)
                              VALUES (:id,:trace,:sequence,:kind,CAST(:data AS jsonb))
                              ON CONFLICT ON CONSTRAINT agent_event_progress_unique DO NOTHING"""),
                      {**job, "sequence": sequence, "kind": kind, "data": json.dumps(data)})

    def read_events(self, owner, task_id, after, limit=100, *, validate=False):
        if not 1 <= limit <= 100:
            raise ValueError("invalid event batch size")
        # One MVCC snapshot sees both the final event and its terminal status.
        with self.session() as s:
            result = s.execute(text("""
                SELECT t.status, CASE WHEN :validate THEN COALESCE((
                    SELECT max(event_id) FROM agent_events WHERE task_id=t.id
                ), 0) END AS latest, e.event_id, e.task_id, e.trace_id, e.sequence,
                e.kind, e.data, e.created_at
                FROM agent_tasks t
                LEFT JOIN LATERAL (
                    SELECT * FROM agent_events WHERE task_id=t.id AND event_id>:after
                    ORDER BY event_id LIMIT :limit
                ) e ON true
                WHERE t.id=:id AND t.owner=:owner
                ORDER BY e.event_id
            """), {"owner": owner, "id": task_id, "after": after, "limit": limit,
                  "validate": validate}).mappings().all()
        if not result:
            raise TaskError("not_found")
        if validate and after > result[0]["latest"]:
            raise TaskError("invalid_event_cursor")
        fields = ("event_id", "task_id", "trace_id", "sequence", "kind", "data", "created_at")
        return result[0]["status"], [{key: item[key] for key in fields}
                                     for item in result if item["event_id"] is not None]
