
"""Lease-backed dispatcher for the existing synchronous AgentService."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import logging
from threading import Event, Thread
from uuid import uuid4

import psycopg
from langchain_core.messages import ToolMessage
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from stm32_diagnostic_agent.exceptions import BudgetExceeded
from stm32_diagnostic_agent.execution import ExecutionStopped, execution_control
from stm32_diagnostic_agent.service import AgentService, ExecutionContext
from stm32_diagnostic_agent.tasks.checkpoints import open_saver
from stm32_diagnostic_agent.tasks.database import OwnershipLost, row
from stm32_diagnostic_agent.tasks.events import project_progress
from stm32_diagnostic_agent.workflow.approval import verify_pending
from stm32_diagnostic_agent.workflow.checkpoint import require_closed_thread

logger = logging.getLogger(__name__)
SUCCESS = {"completed", "insufficient"}


class CancelledBeforeStart(Exception):
    """No invocation or approval consumption has begun."""


class Control:
    def __init__(self, repo, job):
        self.repo, self.job = repo, job
        self.stop = Event()
        self.metadata = {"business_task_id": job["id"], "attempt_trace_id": job["trace"],
                         "execution_token": job["token"]}

    def check(self):
        if self.stop.is_set():
            raise ExecutionStopped()

    def sleep(self, seconds):
        self.stop.wait(seconds)
        self.check()

    def progress(self, event):
        data = project_progress(self.job, event)
        if data is None:
            return
        try:
            self.repo.append_progress(self.job, event.kind, event.sequence, data)
        except OwnershipLost:
            self.stop.set()
            raise ExecutionStopped() from None
        # ServiceEvent disables this callback on an ordinary persistence exception.
        # ExecutionStopped crosses that boundary and stops the execution itself.

    def admit(self):
        self.check()
        try:
            with self.repo.session.begin() as s:
                task = self.repo.guard(s, self.job)
                if task["cancel"] and task["action"] != "CLOSE_APPROVAL":
                    raise ExecutionStopped()
        except (OwnershipLost, SQLAlchemyError):
            raise ExecutionStopped() from None

    def tool(self, request, execute):
        self.check()
        call = request.tool_call
        # The model's call ID belongs to a persisted assistant message. Keep the
        # operation stable across resumes and bind it to the authorized arguments.
        payload = [self.job["id"], call["id"], call["name"], call["args"]]
        operation = sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
        data = {**self.job, "op": operation, "name": call["name"],
                "side_effect": int(call["name"] in self.side_effect_tools)}
        try:
            with self.repo.session.begin() as s:
                task = self.repo.guard(s, self.job)
                if task["cancel"]:
                    raise ExecutionStopped()
                previous = row(s, "SELECT status,result FROM agent_tool_executions WHERE id=:op", data)
                if previous:
                    if previous["status"] == "RECORDED":
                        return ToolMessage.model_validate(previous["result"])
                    raise ExecutionStopped()
                s.execute(text("""INSERT INTO agent_tool_executions(id,task_id,name,status,token,side_effect)
                                  VALUES (:op,:id,:name,'IN_FLIGHT',:token,:side_effect)"""), data)
                request.runtime.context.tool_call_count += 1
            self.check()
            reply = execute(request)
            # Errors can mean lost acknowledgements. No tool-name heuristic
            # is used to infer that a failed response had no effect.
            status = "RECORDED" if reply.status == "success" else "UNKNOWN"
            with self.repo.session.begin() as s:
                self.repo.guard(s, self.job)
                s.execute(text("""UPDATE agent_tool_executions SET status=:state,result=CAST(:result AS jsonb)
                                  WHERE id=:op"""),
                          {**data, "state": status, "result": reply.model_dump_json()})
            if status == "UNKNOWN" and call["name"] in self.side_effect_tools:
                raise ExecutionStopped()
            return reply
        except (OwnershipLost, SQLAlchemyError):
            raise ExecutionStopped() from None

    side_effect_tools = frozenset()


class Runtime:
    def __init__(self, repo, dsn, workflow_factory, *, slots=2, poll=0.25, lease=30, heartbeat=5,
                 side_effect_tools=frozenset()):
        if slots < 1 or not 0 < poll <= heartbeat < lease:
            raise ValueError("invalid Runtime capacity or lease")
        self.repo, self.dsn, self.workflow_factory = repo, dsn, workflow_factory
        self.slots, self.poll, self.lease, self.heartbeat = slots, poll, lease, heartbeat
        self.side_effect_tools = side_effect_tools
        self.worker = uuid4().hex
        self.shutdown = Event()
        self.thread = Thread(target=self._dispatch, name="agent-dispatch")

    def start(self):
        self.thread.start()

    def close(self):
        self.shutdown.set()
        self.thread.join()

    def _dispatch(self):
        from time import monotonic

        active = {}
        with ThreadPoolExecutor(self.slots, thread_name_prefix="agent-worker") as pool:
            while not self.shutdown.is_set() or active:
                for future, (control, due) in list(active.items()):
                    if future.done():
                        try:
                            self._finish(control.job, future.result())
                        except Exception:
                            logger.warning("Agent result requires recovery", exc_info=False)
                        del active[future]
                    elif monotonic() >= due:
                        try:
                            current = self.repo.renew(control.job, self.lease)
                            if not current or current["cancel"] and control.job["action"] != "CLOSE_APPROVAL":
                                control.stop.set()
                        except Exception:
                            control.stop.set()
                        active[future] = control, monotonic() + self.heartbeat
                if not self.shutdown.is_set():
                    try:
                        self.repo.expire()
                        self._reconcile_one()
                        while len(active) < self.slots and not self.shutdown.is_set():
                            job = self.repo.claim(self.worker, self.lease)
                            if not job:
                                break
                            control = Control(self.repo, job)
                            control.side_effect_tools = self.side_effect_tools
                            active[pool.submit(self._execute, control)] = control, monotonic()
                    except Exception:
                        logger.warning("Agent dispatcher database operation failed", exc_info=False)
                # Keep heartbeats alive during graceful shutdown until threads exit.
                if active and self.shutdown.is_set():
                    Event().wait(self.poll)
                else:
                    self.shutdown.wait(self.poll)

    def _execute(self, control):
        job = control.job
        context = ExecutionContext(job["owner"], job["id"], job["thread_id"], job["trace"])
        config = {"configurable": {"thread_id": job["thread_id"]}}
        try:
            with open_saver(self.dsn, job) as saver:
                lock = saver.conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 2))",
                                          (job["thread_id"],)).fetchone()
                if not lock[0]:
                    return ("REQUEUE", None, None)
                workflow = self.workflow_factory(saver)
                service = AgentService(workflow, owner_of=lambda _: job["owner"])
                decision = self._mark_started(job, workflow, config)
                binding = execution_control.set(control)
                try:
                    if job["action"] == "INVOKE":
                        output = service.invoke({"query": job["query"]}, context=context, progress=control.progress)
                    else:
                        output = service.resume(job["approval_id"], decision, context=context, progress=control.progress)
                    snapshot = workflow.get_state(config)
                    if output.status == "pending_approval":
                        self._verify_snapshot(job, snapshot)
                        verify_pending(snapshot, workflow.approval_signature)
                        return ("WAITING_APPROVAL", asdict(output), snapshot.config["configurable"]["checkpoint_id"])
                    if output.status in SUCCESS or output.status == "rejected":
                        self._verify_snapshot(job, snapshot)
                        require_closed_thread(snapshot)
                    status = ("SUCCEEDED" if output.status in SUCCESS else
                              "CANCELLED" if output.status == "rejected" else
                              "TIMED_OUT" if output.status == "timed_out" else "FAILED")
                    if status in {"FAILED", "TIMED_OUT"}:
                        try:
                            self._verify_snapshot(job, snapshot)
                            require_closed_thread(snapshot)
                        except (ValueError, OwnershipLost):
                            return (status, None, None)
                    return (status, asdict(output), None)
                finally:
                    execution_control.reset(binding)
        except CancelledBeforeStart:
            return ("REQUEUE", None, None)
        except (ExecutionStopped, asyncio.CancelledError):
            return ("CANCELLED" if control.stop.is_set() else "NEEDS_REVIEW", None, None)
        except BudgetExceeded as error:
            return ("TIMED_OUT" if error.code == "task_timeout" else "FAILED", None, None)
        except Exception:
            return ("NEEDS_REVIEW", None, None)

    @staticmethod
    def _verify_snapshot(job, snapshot, *, current=True):
        info = snapshot.metadata or {}
        if info.get("business_task_id") != job["id"] or (
            current and (info.get("execution_token") != job["token"] or info.get("attempt_trace_id") != job["trace"])
        ):
            raise OwnershipLost()

    def _mark_started(self, job, workflow, config):
        with self.repo.session.begin() as s:
            task = self.repo.guard(s, job)
            if task["cancel"] and job["action"] != "CLOSE_APPROVAL":
                raise CancelledBeforeStart()
            decision = None
            if job["action"] != "INVOKE":
                approval = row(s, "SELECT * FROM agent_approvals WHERE id=:approval_id AND task_id=:id", job)
                snapshot = workflow.get_state(config)
                self._verify_snapshot(job, snapshot, current=False)
                verify_pending(snapshot, workflow.approval_signature)
                if (not approval or approval["consumed"] or
                    snapshot.config["configurable"]["checkpoint_id"] != approval["checkpoint_id"]
                    or snapshot.values["approval_id"] != approval["id"]):
                    raise OwnershipLost()
                decision = "reject" if job["action"] == "CLOSE_APPROVAL" else approval["decision"]
                if decision not in ("approve", "reject"):
                    raise OwnershipLost()
                s.execute(text("UPDATE agent_approvals SET consumed=1 WHERE id=:approval_id"), job)
            s.execute(text("UPDATE agent_attempts SET phase='STARTED' WHERE trace=:trace"), job)
            return decision

    def _finish(self, job, outcome):
        status, result, checkpoint = outcome
        with self.repo.session.begin() as s:
            task = self.repo.guard(s, job)
            s.execute(text("""UPDATE agent_tool_executions SET status='UNKNOWN'
                              WHERE task_id=:id AND status='IN_FLIGHT'"""), job)
            uncertain = row(s, """SELECT id FROM agent_tool_executions WHERE task_id=:id
                                  AND status='UNKNOWN' AND side_effect=1 LIMIT 1""", job)
            if uncertain:
                status, result = "NEEDS_REVIEW", None
            approval_id = None
            if status == "WAITING_APPROVAL":
                approval_id = result["approval_id"]
                s.execute(text("""INSERT INTO agent_approvals(id,task_id,checkpoint_id)
                                  VALUES (:approval,:id,:checkpoint)"""),
                          {**job, "approval": approval_id, "checkpoint": checkpoint})
                if task["cancel"]:
                    status = "REQUEUE_CLOSE"
            elif task["cancel"] and status in {"SUCCEEDED", "FAILED", "CANCELLED"}:
                status = "CANCELLED" if result is not None or job["action"] == "INVOKE" else "NEEDS_REVIEW"
            elif status == "CANCELLED" and not task["cancel"] and not result:
                status = "NEEDS_REVIEW"
            action = "CLOSE_APPROVAL" if status == "REQUEUE_CLOSE" else job["action"]
            if status == "REQUEUE" and task["cancel"]:
                if job["action"] == "INVOKE":
                    status = "CANCELLED"
                else:
                    status, action = "REQUEUE_CLOSE", "CLOSE_APPROVAL"
            if status in {"REQUEUE", "REQUEUE_CLOSE"}:
                status = "QUEUED"
                approval_id = approval_id or task["approval_id"]
            # An interrupted graph may still contain an open tool protocol.
            if (status in {"CANCELLED", "TIMED_OUT", "FAILED"} and result is None
                    and outcome[0] != "REQUEUE"):
                s.execute(text("UPDATE agent_sessions SET frozen=1 WHERE thread_id=:thread_id"), job)
            s.execute(text("""UPDATE agent_tasks SET status=:status,action=:action,lease=NULL,
                              approval_id=:approval,result=CAST(:result AS jsonb),error=:error,
                              ready=clock_timestamp()+make_interval(secs=>:delay) WHERE id=:id"""),
                      {**job, "status": status, "action": action, "approval": approval_id,
                       "result": json.dumps(result), "error": "execution_uncertain" if status == "NEEDS_REVIEW" else None,
                       "delay": 1 if outcome[0] == "REQUEUE" else 0})
            s.execute(text("UPDATE agent_attempts SET finished=clock_timestamp() WHERE trace=:trace"), job)
            self.repo.append_status_change(s, task, status)

    def _reconcile_one(self):
        """Recover verified final or approval snapshots, never run graph nodes here."""
        with self.repo.session.begin() as s:
            job = row(s, """SELECT * FROM agent_tasks WHERE status='NEEDS_REVIEW' AND error='lease_expired'
                            AND ready<=clock_timestamp() ORDER BY ready LIMIT 1 FOR UPDATE SKIP LOCKED""", {})
            if not job:
                return
            if row(s, """SELECT id FROM agent_tool_executions WHERE task_id=:id AND status='UNKNOWN'
                         AND side_effect=1 LIMIT 1""", job):
                s.execute(text("UPDATE agent_tasks SET error='tool_outcome_unknown' WHERE id=:id"), job)
                return
            with open_saver(self.dsn) as saver:
                if not saver.conn.execute("SELECT pg_try_advisory_lock(hashtextextended(%s, 2))",
                                          (job["thread_id"],)).fetchone()[0]:
                    s.execute(text("UPDATE agent_tasks SET ready=clock_timestamp()+interval '1 second' WHERE id=:id"), job)
                    return
                s.execute(text("UPDATE agent_tasks SET error='recovery_unverified' WHERE id=:id"), job)
                workflow = self.workflow_factory(saver)
                snapshot = workflow.get_state({"configurable": {"thread_id": job["thread_id"]}})
                try:
                    self._verify_snapshot(job, snapshot)
                    state = snapshot.values
                    if (state.get("status") == "pending_approval" and not job["cancel"]
                            and state.get("approval_id") != job["approval_id"]):
                        verify_pending(snapshot, workflow.approval_signature)
                        approval_id = state["approval_id"]
                        s.execute(text("""INSERT INTO agent_approvals(id,task_id,checkpoint_id)
                                          VALUES (:approval,:id,:checkpoint)"""),
                                  {**job, "approval": approval_id,
                                   "checkpoint": snapshot.config["configurable"]["checkpoint_id"]})
                        s.execute(text("""UPDATE agent_tasks SET status='WAITING_APPROVAL',
                                          approval_id=:approval,error=NULL WHERE id=:id"""),
                                  {**job, "approval": approval_id})
                        self.repo.append_status_change(s, job, "WAITING_APPROVAL")
                    elif state.get("status") in SUCCESS | {"rejected"} and not snapshot.interrupts:
                        require_closed_thread(snapshot)
                        status = "CANCELLED" if job["cancel"] or state["status"] == "rejected" else "SUCCEEDED"
                        s.execute(text("""UPDATE agent_tasks SET status=:status,error=NULL,
                                          result=CAST(:result AS jsonb) WHERE id=:id"""),
                                  {**job, "status": status,
                                   "result": json.dumps({"answer": state.get("result"), "status": state["status"]})})
                        self.repo.append_status_change(s, job, status)
                except (ValueError, OwnershipLost):
                    return
