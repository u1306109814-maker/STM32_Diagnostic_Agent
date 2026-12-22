"""Public event projection and SSE framing."""
import json
import re

from stm32_diagnostic_agent.workflow.observability import NODE_NAMES

PROGRESS_KINDS = {"node_completed", "resumed", "paused", "finished", "failed"}
PROGRESS_STATUSES = {"pending_approval", "completed", "insufficient", "failed",
                     "budget_exhausted", "timed_out", "rejected"}
TERMINAL_STATUSES = {"SUCCEEDED", "FAILED", "CANCELLED", "TIMED_OUT"}
BUSINESS_STATUSES = TERMINAL_STATUSES | {"QUEUED", "RUNNING", "WAITING_APPROVAL", "NEEDS_REVIEW"}
RETRY = "retry: 3000\n\n"
HEARTBEAT = ": heartbeat\n\n"


def project_progress(job, event):
    """Use job identity and keep only known public values."""
    if (event.task_id, event.trace_id, event.thread_id) != (job["id"], job["trace"], job["thread_id"]):
        return None
    if event.kind not in PROGRESS_KINDS or type(event.sequence) is not int or not 1 <= event.sequence <= 2147483647:
        return None
    if event.kind == "node_completed":
        return {"node": event.node} if event.node in NODE_NAMES else None
    if event.kind == "resumed":
        return {}
    return {"status": event.status} if event.status in PROGRESS_STATUSES else {}


def parse_cursor(last_event_id, after):
    raw = last_event_id if last_event_id is not None else after
    if raw is None:
        return 0
    if not re.fullmatch(r"[0-9]{1,19}", raw) or int(raw) > 9223372036854775807:
        raise ValueError("invalid_event_cursor")
    return int(raw)


def encode_event(event):
    public = {key: event[key] for key in ("event_id", "task_id", "trace_id", "sequence", "kind", "data")}
    public["created_at"] = event["created_at"].isoformat()
    payload = json.dumps(public, ensure_ascii=False, separators=(",", ":"))
    return f"id: {public['event_id']}\nevent: {public['kind']}\ndata: {payload}\n\n"
