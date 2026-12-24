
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
from stm32_diagnostic_agent.tasks.policy import is_valid_device_id, known_device_ids, role_allows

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
    def __init__(
        self,
        dsn,
        *,
        secure_mode: bool = False,
        max_active_per_user: int | None = None,
        max_running_per_user: int | None = None,
        approval_ttl_seconds: int = 900,
        device_path: str = "data/mock/devices.json",
    ):
        self.secure_mode = bool(secure_mode)
        self.max_active_per_user = 5 if (self.secure_mode and max_active_per_user is None) else max_active_per_user
        self.max_running_per_user = 2 if (self.secure_mode and max_running_per_user is None) else max_running_per_user
        self.approval_ttl_seconds = int(approval_ttl_seconds)
        self.device_path = device_path
        self.engine = create_engine(dsn.replace("postgresql://", "postgresql+psycopg://", 1),
                                    pool_pre_ping=True, pool_size=5, max_overflow=5,
                                    pool_timeout=5,
                                    connect_args={"connect_timeout": 5, "options": self._connection_options(dsn)})
        self.session = sessionmaker(self.engine)

    def upsert_user(self, user_id: str, role: str, *, enabled: bool = True) -> None:
        with self.session.begin() as s:
            s.execute(text("""
                INSERT INTO agent_users(id, role, enabled, updated_at)
                VALUES (:id, :role, :enabled, clock_timestamp())
                ON CONFLICT (id) DO UPDATE
                SET role = EXCLUDED.role, enabled = EXCLUDED.enabled, updated_at = clock_timestamp()
            """), {"id": user_id, "role": role, "enabled": enabled})

    def set_device_permission(
        self,
        user_id: str,
        device_id: str,
        *,
        can_read: bool = False,
        can_write: bool = False,
        can_approve: bool = False,
    ) -> None:
        with self.session.begin() as s:
            s.execute(text("""
                INSERT INTO agent_device_permissions(user_id, device_id, can_read, can_write, can_approve)
                VALUES (:user_id, :device_id, :can_read, :can_write, :can_approve)
                ON CONFLICT (user_id, device_id) DO UPDATE
                SET can_read = EXCLUDED.can_read,
                    can_write = EXCLUDED.can_write,
                    can_approve = EXCLUDED.can_approve
            """), {
                "user_id": user_id, "device_id": device_id,
                "can_read": can_read, "can_write": can_write, "can_approve": can_approve,
            })

    @staticmethod
    def _get_user(session, user_id: str, *, for_update: bool = False):
        suffix = " FOR UPDATE" if for_update else ""
        return row(session, f"SELECT id, role, enabled FROM agent_users WHERE id=:id{suffix}", {"id": user_id})

    @staticmethod
    def _get_device_perm(session, user_id: str, device_id: str | None):
        if not device_id:
            return None
        return row(session, """
            SELECT can_read, can_write, can_approve
            FROM agent_device_permissions
            WHERE user_id=:user_id AND device_id=:device_id
        """, {"user_id": user_id, "device_id": device_id})

    @staticmethod
    def _connection_options(dsn):
        from psycopg.conninfo import conninfo_to_dict

        options = conninfo_to_dict(dsn).get("options", "")
        return f"{options} -c lock_timeout=1500ms -c statement_timeout=5000ms"

    def submit(self, owner, thread_id, idem, query, *, device_id=None):
        if self.secure_mode:
            if not is_valid_device_id(device_id) or device_id not in known_device_ids(self.device_path):
                raise TaskError("invalid_device")
            digest = sha256(json.dumps([thread_id, device_id, query], ensure_ascii=False).encode()).hexdigest()
        else:
            digest = sha256(json.dumps([thread_id, query], ensure_ascii=False).encode()).hexdigest()
        data = dict(owner=owner, thread_id=thread_id, idem=idem, query=query,
                    device_id=device_id, id=uuid4().hex, digest=digest)
        with self.session.begin() as s:
            # Serialize repeated idempotency keys even when they target different threads.
            s.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 1))"),
                      {"key": f"{len(owner)}:{owner}{idem}"})
            if self.secure_mode:
                user = self._get_user(s, owner, for_update=True)
                if not user or not user["enabled"]:
                    raise TaskError("user_disabled")
                if not role_allows(user["role"], "diagnose_read"):
                    raise TaskError("role_forbidden")
                perm = self._get_device_perm(s, owner, device_id)
                if not perm or not perm["can_read"]:
                    raise TaskError("device_access_denied")
            prior = row(s, "SELECT * FROM agent_tasks WHERE owner=:owner AND idem=:idem", data)
            if prior:
                if self.secure_mode and (prior.get("device_id") != device_id or prior["request_hash"] != digest):
                    raise TaskError("idempotency_conflict")
                if prior["request_hash"] != digest:
                    raise TaskError("idempotency_conflict")
                return prior
            if self.max_active_per_user is not None:
                active_count = s.execute(
                    text(f"SELECT count(*) FROM agent_tasks WHERE owner=:owner AND status NOT IN ({TERMINAL})"),
                    data,
                ).scalar_one()
                if active_count >= self.max_active_per_user:
                    raise TaskError("active_quota_exceeded")
            if self.secure_mode:
                s.execute(text("""INSERT INTO agent_sessions(thread_id,owner,device_id)
                                  VALUES (:thread_id,:owner,:device_id) ON CONFLICT DO NOTHING"""), data)
                account = row(s, "SELECT owner,frozen,device_id FROM agent_sessions WHERE thread_id=:thread_id FOR UPDATE", data)
            else:
                s.execute(text("""INSERT INTO agent_sessions(thread_id,owner) VALUES (:thread_id,:owner)
                                  ON CONFLICT DO NOTHING"""), data)
                account = row(s, "SELECT owner,frozen,device_id FROM agent_sessions WHERE thread_id=:thread_id FOR UPDATE", data)
            if account["owner"] != owner:
                raise TaskError("not_found")
            if not self.secure_mode and account.get("device_id") is not None:
                raise TaskError("not_found")
            if self.secure_mode and (account.get("device_id") is None or account.get("device_id") != device_id):
                raise TaskError("session_device_mismatch")
            if account["frozen"]:
                raise TaskError("thread_frozen")
            if row(s, f"SELECT id FROM agent_tasks WHERE thread_id=:thread_id AND status NOT IN ({TERMINAL})", data):
                raise TaskError("thread_busy")
            if self.secure_mode:
                created = row(s, """INSERT INTO agent_tasks(id,thread_id,owner,idem,query,request_hash,status,device_id)
                                 VALUES (:id,:thread_id,:owner,:idem,:query,:digest,'QUEUED',:device_id) RETURNING *""", data)
            else:
                created = row(s, """INSERT INTO agent_tasks(id,thread_id,owner,idem,query,request_hash,status)
                                 VALUES (:id,:thread_id,:owner,:idem,:query,:digest,'QUEUED') RETURNING *""", data)
            self.append_business_event(s, created["id"], "task_created", {"status": "QUEUED"})
            return created

    def get(self, owner, task_id):
        with self.session() as s:
            found = row(s, "SELECT * FROM agent_tasks WHERE id=:id AND owner=:owner AND ((device_id IS NOT NULL)=:mode)",
                        dict(id=task_id, owner=owner, mode=self.secure_mode))
            if not found:
                raise TaskError("not_found")
            if self.secure_mode:
                user = self._get_user(s, owner)
                if not user or not user["enabled"]:
                    raise TaskError("user_disabled")
                if not role_allows(user["role"], "diagnose_read"):
                    raise TaskError("role_forbidden")
                if not found.get("device_id"):
                    raise TaskError("device_access_denied")
                perm = self._get_device_perm(s, owner, found["device_id"])
                if not perm or not perm["can_read"]:
                    raise TaskError("device_access_denied")
            return found

    def get_approval(self, caller_id, task_id, approval_id):
        with self.session() as s:
            if self.secure_mode:
                user = self._get_user(s, caller_id)
                if not user or not user["enabled"]:
                    raise TaskError("user_disabled")
                if not role_allows(user["role"], "approve"):
                    raise TaskError("role_forbidden")
            task = row(s, "SELECT * FROM agent_tasks WHERE id=:id", {"id": task_id})
            if not task:
                raise TaskError("not_found")
            if self.secure_mode:
                if task["owner"] == caller_id:
                    raise TaskError("self_approval_forbidden")
                if not task.get("device_id"):
                    raise TaskError("session_device_mismatch")
                perm = self._get_device_perm(s, caller_id, task["device_id"])
                if not perm or not perm["can_approve"]:
                    raise TaskError("device_approve_denied")
            elif task["owner"] != caller_id or task.get("device_id") is not None:
                raise TaskError("not_found")
            approval = row(s, "SELECT * FROM agent_approvals WHERE id=:approval AND task_id=:id",
                           {"approval": approval_id, "id": task_id})
            if not approval:
                raise TaskError("not_found")
            summary = approval.get("summary") or {}
            return {
                "approval_id": approval["id"],
                "task_id": task["id"],
                "requester_id": task["owner"],
                "device_id": task.get("device_id"),
                "decision": approval["decision"],
                "consumed": bool(approval["consumed"]),
                "approver_id": approval.get("approver_id"),
                "decided_at": approval["decided_at"].isoformat() if approval.get("decided_at") else None,
                "expires_at": approval["expires_at"].isoformat() if approval.get("expires_at") else None,
                "tools": summary.get("tools", []),
            }

    def request(self, owner, task_id, *, approval_id=None, decision=None):
        data = dict(owner=owner, id=task_id, approval=approval_id, decision=decision,
                    ttl=self.approval_ttl_seconds)
        with self.session.begin() as s:
            if approval_id is not None and self.secure_mode:
                user = self._get_user(s, owner, for_update=True)
                if not user or not user["enabled"]:
                    raise TaskError("user_disabled")
                if not role_allows(user["role"], "approve"):
                    raise TaskError("role_forbidden")
                task = row(s, "SELECT * FROM agent_tasks WHERE id=:id FOR UPDATE", data)
                if not task:
                    raise TaskError("not_found")
                if task["owner"] == owner:
                    raise TaskError("self_approval_forbidden")
                if not task.get("device_id"):
                    raise TaskError("session_device_mismatch")
                perm = self._get_device_perm(s, owner, task["device_id"])
                if not perm or not perm["can_approve"]:
                    raise TaskError("device_approve_denied")
            else:
                if self.secure_mode:
                    user = self._get_user(s, owner)
                    if not user or not user["enabled"]:
                        raise TaskError("user_disabled")
                task = row(s, "SELECT * FROM agent_tasks WHERE id=:id AND owner=:owner AND ((device_id IS NOT NULL)=:mode) FOR UPDATE", {**data, "mode": self.secure_mode})
                if not task:
                    raise TaskError("not_found")
            if approval_id is not None:
                if task["status"] != "WAITING_APPROVAL" or task["approval_id"] != approval_id:
                    raise TaskError("approval_not_pending")
                if decision not in ("approve", "reject"):
                    raise TaskError("invalid_approval_decision")
                if self.secure_mode:
                    pending = row(s, """SELECT * FROM agent_approvals
                                        WHERE id=:approval AND task_id=:id AND decision IS NULL FOR UPDATE""", data)
                    if not pending:
                        raise TaskError("approval_not_pending")
                    summary = pending.get("summary")
                    if not isinstance(summary, dict) or not summary.get("valid", False) or summary.get("device_id") != task.get("device_id"):
                        raise TaskError("invalid_approval_batch")
                    updated_approval = row(s, """
                        UPDATE agent_approvals
                        SET decision=:decision,
                            approver_id=:owner,
                            decided_at=clock_timestamp(),
                            expires_at=CASE WHEN :decision='approve'
                                            THEN clock_timestamp() + make_interval(secs=>:ttl)
                                            ELSE NULL END
                        WHERE id=:approval AND task_id=:id AND decision IS NULL
                        RETURNING id
                    """, data)
                    if not updated_approval:
                        raise TaskError("approval_not_pending")
                else:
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
        excluded: list[str] = []
        while True:
            with self.session.begin() as s:
                job = row(s, """
                    SELECT t.* FROM agent_tasks t
                    WHERE t.status='QUEUED' AND t.ready<=clock_timestamp()
                      AND ((t.device_id IS NOT NULL) = :secure_mode)
                      AND (CAST(:max_running AS integer) IS NULL OR (
                          SELECT count(*) FROM agent_tasks r
                          WHERE r.owner=t.owner AND r.status='RUNNING'
                      ) < :max_running)
                      AND (cardinality(CAST(:excluded AS text[])) = 0
                           OR NOT (t.owner = ANY(CAST(:excluded AS text[]))))
                    ORDER BY t.ready, t.id
                    LIMIT 1
                    FOR UPDATE OF t SKIP LOCKED
                """, {
                    "secure_mode": self.secure_mode,
                    "max_running": self.max_running_per_user,
                    "excluded": excluded,
                })
                if not job:
                    return None
                if self.max_running_per_user is not None:
                    s.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:owner, 3))"),
                              {"owner": job["owner"]})
                    running_count = s.execute(
                        text("SELECT count(*) FROM agent_tasks WHERE owner=:owner AND status='RUNNING'"),
                        {"owner": job["owner"]},
                    ).scalar_one()
                    if running_count >= self.max_running_per_user:
                        excluded.append(job["owner"])
                        continue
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

    def require_execution_access(self, session, task):
        account = self._get_user(session, task["owner"])
        permission = self._get_device_perm(session, task["owner"], task["device_id"])
        if (not task["device_id"] or not account or not account["enabled"]
                or not role_allows(account["role"], "diagnose_read")
                or not permission or not permission["can_read"]):
            raise OwnershipLost()

    def check_event_access(self, owner, task_id):
        """Read only the identity and device authorization fields for an SSE frame."""
        with self.session() as session:
            item = row(session, """
                SELECT t.owner, t.device_id, u.enabled, u.role, p.can_read
                FROM agent_tasks t JOIN agent_users u ON u.id=t.owner
                JOIN agent_device_permissions p ON p.user_id=t.owner AND p.device_id=t.device_id
                WHERE t.id=:id AND t.owner=:owner
            """, {"id": task_id, "owner": owner})
            if not item or not item["enabled"] or not item["can_read"] or not role_allows(item["role"], "diagnose_read"):
                raise TaskError("access_revoked")

    def is_ready(self):
        with self.session() as session:
            return session.execute(text("""
                SELECT to_regclass('agent_tasks') IS NOT NULL
                  AND to_regclass('agent_events') IS NOT NULL
                  AND to_regclass('checkpoints') IS NOT NULL
                  AND (NOT :secure OR (to_regclass('agent_users') IS NOT NULL
                                   AND to_regclass('agent_device_permissions') IS NOT NULL))
            """), {"secure": self.secure_mode}).scalar_one()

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
            job = row(s, """SELECT * FROM agent_tasks WHERE status='RUNNING' AND lease<=clock_timestamp() AND ((device_id IS NOT NULL)=:mode)
                            ORDER BY lease LIMIT 1 FOR UPDATE SKIP LOCKED""", {"mode": self.secure_mode})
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
            if self.secure_mode:
                result = s.execute(text("""
                    SELECT t.status, t.device_id, u.enabled AS user_enabled, u.role AS user_role, p.can_read AS device_can_read,
                    CASE WHEN :validate THEN COALESCE((
                        SELECT max(event_id) FROM agent_events WHERE task_id=t.id
                    ), 0) END AS latest, e.event_id, e.task_id, e.trace_id, e.sequence,
                    e.kind, e.data, e.created_at
                    FROM agent_tasks t
                    LEFT JOIN agent_users u ON u.id = t.owner
                    LEFT JOIN agent_device_permissions p ON p.user_id = t.owner AND p.device_id = t.device_id
                    LEFT JOIN LATERAL (
                        SELECT * FROM agent_events WHERE task_id=t.id AND event_id>:after
                        ORDER BY event_id LIMIT :limit
                    ) e ON true
                    WHERE t.id=:id AND t.owner=:owner
                    ORDER BY e.event_id
                """), {"owner": owner, "id": task_id, "after": after, "limit": limit,
                      "validate": validate}).mappings().all()
            else:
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
                    WHERE t.id=:id AND t.owner=:owner AND t.device_id IS NULL
                    ORDER BY e.event_id
                """), {"owner": owner, "id": task_id, "after": after, "limit": limit,
                      "validate": validate}).mappings().all()
        if not result:
            raise TaskError("not_found")
        if self.secure_mode:
            first = result[0]
            if (not first["user_enabled"] or not role_allows(first["user_role"], "diagnose_read")
                    or not first["device_id"] or not first["device_can_read"]):
                raise TaskError("access_revoked")
        if validate and after > result[0]["latest"]:
            raise TaskError("invalid_event_cursor")
        fields = ("event_id", "task_id", "trace_id", "sequence", "kind", "data", "created_at")
        return result[0]["status"], [{key: item[key] for key in fields}
                                     for item in result if item["event_id"] is not None]
