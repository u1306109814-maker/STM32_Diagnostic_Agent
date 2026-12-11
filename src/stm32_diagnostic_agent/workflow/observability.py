"""为单次 Agent 运行记录可公开的进度、耗时和用量。"""

import hashlib
import json
import math
import os
import re
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from uuid import uuid4

from langchain_core.messages import AIMessage
from langsmith import Client
from requests import Session
from urllib3.util import Retry

from stm32_diagnostic_agent.exceptions import BudgetExceeded, ConfigurationError, ErrorKind, RequestError

NODE_NAMES = frozenset({"validate_input", "call_model", "tools", "budget_exhausted", "finalize",
                        "prepare_approval", "human_review", "cancel_tools",
                        "plan_diagnosis", "diagnostic_worker", "aggregate_results", "synthesize"})
_TOOLS = frozenset({"get_device_id", "read_temperature", "read_voltage", "read_fault_code", "search_knowledge",
                    "activate_skill", "read_skill_resource"})
_KINDS = frozenset(ErrorKind) | {
    "model_response", "tool_execution", "task_timeout", "tool_timeout", "unknown_tool",
    "tool_failed", "storage", "not_found", "empty", "filtered",
    "skill_unavailable", "skill_unknown", "skill_not_activated", "skill_changed", "skill_access_denied",
    "skill_load_failed", "skill_budget_exhausted",
}
_REASONS = {
    "completed", "insufficient_evidence", "unresolved_tools", "model_budget", "tool_budget",
    "max_rounds", "max_tool_calls", "task_timeout", "node_timeout", "graph_recursion_limit",
    "retry_exhausted", "internal_error", "configuration", "tool_protocol", "invalid_tool_association",
    "incomplete_answer", "empty_answer", "human_rejected", "no_tasks", "no_evidence", "all_tasks_failed",
    "partial_checks", "task_budget", "request_budget", "model_error", "invalid_citations",
    "skill_approval_changed",
    "structured_invalid", "structured_unsupported", "structured_request_rejected", "output_validation",
    "rerank_fallback", "retrieval_error", "storage",
}
_STATUSES = {"running", "ok", "error", "skipped", "completed", "insufficient", "failed", "budget_exhausted",
             "timed_out", "pending_approval", "rejected", "partial"}
_LABEL = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}\Z")
_REQUEST_SERVICES = {"llm", "embedding", "rerank"}
_USAGE_FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def safe_kind(value: object) -> str:
    """将外部错误映射到公开分类。"""
    return str(value) if isinstance(value, str) and value in _KINDS else "other"


def safe_outcome(state: dict) -> dict:
    """从业务状态只提取有限的状态值、退出原因和异常分类。"""
    status = state.get("status")
    reason = state.get("exit_reason")
    data = {"status": status if status in _STATUSES else "ok"}
    if isinstance(reason, str):
        prefix, sep, code = reason.partition(":")
        data["exit_reason"] = (
            reason if reason in _REASONS else
            f"{prefix}:{safe_kind(code)}" if sep and prefix in {"llm", "tool"} else "other"
        )
    if "error_kind" in state:
        data["error_kind"] = safe_kind(state["error_kind"])
    return data


def _error_kind(error: Exception) -> str:
    """从已有异常体系提取错误分类，舍弃异常正文。"""
    if isinstance(error, RequestError):
        return safe_kind(error.kind)
    if isinstance(error, BudgetExceeded):
        return "budget"
    if isinstance(error, ConfigurationError):
        return "configuration"
    if isinstance(error, ValueError):
        return "invalid_arguments"
    return "other"


@dataclass
class TokenUsage:
    """按模型回复去重，缺失用量保留为未知。"""

    totals: dict[str, int] = field(default_factory=lambda: dict.fromkeys(_USAGE_FIELDS, 0))
    seen_ids: set[str] = field(default_factory=set)
    anonymous_replies: dict[int, AIMessage] = field(default_factory=dict)
    known: int = 0

    def record(self, reply: AIMessage) -> None:
        """只累计供应商提供的完整非负计数。"""
        if id(reply) in self.anonymous_replies:
            return
        if reply.id is None:
            # add_messages 可能在提交时为同一个对象补齐 ID。
            self.anonymous_replies[id(reply)] = reply
        else:
            if reply.id in self.seen_ids:
                return
            self.seen_ids.add(reply.id)
        usage = reply.usage_metadata
        if usage is not None and all(type(usage.get(key)) is int and usage[key] >= 0 for key in _USAGE_FIELDS):
            self.known += 1
            for key in _USAGE_FIELDS:
                self.totals[key] += usage[key]

    def summary(self, attempts: int) -> dict:
        """只有所有尝试都有用量时才能给出完整总计。"""
        unknown = max(0, attempts - self.known)
        return {
            **{key: count if self.known and not unknown else None for key, count in self.totals.items()},
            "known_totals": dict(self.totals) if self.known else None,
            "known_attempts": self.known, "unknown_attempts": unknown,
        }


@dataclass
class Span:
    """为单个任务、节点、模型尝试或工具保存父子关系和结束摘要。"""

    span_id: str
    parent_id: str | None
    kind: str
    name: str
    metadata: dict
    outcome: dict = field(default_factory=dict)


class TraceRecorder:
    """记录安全事件，并按需写入日志或调用进度回调。"""

    def __init__(self, clock: Callable[[], float], *, local: bool, cloud: bool,
                 directory: Path = Path("logs/traces"), progress: Callable[[dict], None] | None = None) -> None:
        self.trace_id = str(uuid4())
        self.clock = clock
        self.path = directory / f"{self.trace_id}.jsonl" if local else None
        self.local_status = "enabled" if local else "disabled"
        self.cloud = cloud
        self.progress = progress
        self.events: list[dict] = []
        self._sink_lock = Lock()
        self._progress_lock = Lock()
        self.current: ContextVar[Span | None] = ContextVar("workflow_span", default=None)

    def emit(self, span: Span, event: str, *, notify: bool = True, **metadata: object) -> None:
        """写入已由调用点投影的字段，必要时同步推送进度。"""
        if not (self.cloud or self.path or self.progress):
            return
        row = {
            "trace_id": self.trace_id, "span_id": span.span_id, "parent_id": span.parent_id,
            "kind": span.kind, "name": span.name, "event": event,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": {**span.metadata, **metadata},
        }
        with self._sink_lock:
            if self.cloud:
                self.events.append(row)
            if self.path is not None and self.local_status == "enabled":
                try:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    with self.path.open("a", encoding="utf-8") as log:
                        log.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                except (OSError, ValueError):
                    self.local_status = "failed"
        if self.progress is not None and notify:
            with self._progress_lock:
                self.progress(deepcopy(row))

    @contextmanager
    def span(self, kind: str, name: str, **metadata: object) -> Iterator[Span]:
        """记录开始和结束，连失败且未提交的节点尝试也会保留。"""
        parent = self.current.get()
        span = Span(str(uuid4()) if parent else self.trace_id, parent.span_id if parent else None,
                    kind, name, metadata)
        token = self.current.set(span)
        started = self.clock()
        try:
            self.emit(span, "start", notify=kind != "task")
            yield span
        except Exception as error:
            span.outcome.update(status="error", error_kind=_error_kind(error))
            raise
        finally:
            try:
                elapsed = self.clock() - started
                self.emit(span, "end", notify=kind != "task",
                          duration_seconds=round(elapsed, 6) if math.isfinite(elapsed) else None,
                          **(span.outcome or {"status": "ok"}))
            finally:
                self.current.reset(token)

    def tool_metadata(self, name: str, call_id: str) -> dict:
        """保留内置工具名称，将模型提供的 ID 转成任务内可关联的摘要。"""
        alias = hashlib.sha256(f"{self.trace_id}:{call_id}".encode("utf-8", errors="replace")).hexdigest()[:24]
        return {"tool_name": name if name in _TOOLS else "other", "tool_call_id": alias}

    def request_retry(self, service: str, attempt: int, error_kind: ErrorKind, delay: float) -> None:
        """记录底层已实际发起的额外请求，避免把退避计划计为重试。"""
        if self.current.get() is not None and service in _REQUEST_SERVICES:
            self.emit(self.current.get(), "retry", layer="request", service=service, attempt=attempt,
                      error_kind=safe_kind(error_kind), delay_seconds=delay)


def upload_langsmith(events: list[dict]) -> str:
    """仅发送已经投影的 span，避免自动追踪读取图或工具输入。"""
    key = os.environ.get("LANGSMITH_API_KEY", "").strip()
    if not key:
        return "missing_key"
    project = os.environ.get("STM32_LANGSMITH_PROJECT") or "stm32-diagnostic-demo"
    name = os.environ.get("STM32_LANGSMITH_RUN_NAME") or "stm32-agent"
    tags = (os.environ.get("STM32_LANGSMITH_TAGS") or "demo").split(",")
    if not _LABEL.fullmatch(project) or not _LABEL.fullmatch(name) or set(tags) - {"demo", "manual", "offline", "agent"}:
        return "invalid_labels"
    try:
        return _send_langsmith(events, key, project, name, tags)
    except Exception:
        return "failed"


def _send_langsmith(events: list[dict], key: str, project: str, name: str, tags: list[str]) -> str:
    """将已完成的安全 span 投影为一次批量 HTTP 请求。"""
    starts = {row["span_id"]: row for row in events if row["event"] == "start"}
    ends = {row["span_id"]: row for row in events if row["event"] == "end"}
    orders = {}
    payload = []
    span_events: dict[str, list[dict]] = {}
    for row in events:
        if row["event"] not in {"start", "end"}:
            span_events.setdefault(row["span_id"], []).append({
                "name": row["event"], "time": row["timestamp"], "metadata": row["metadata"],
            })
    for span_id, start in starts.items():
        end = ends[span_id]
        parent_id = start["parent_id"]
        dotted_time = datetime.fromisoformat(start["timestamp"]).strftime("%Y%m%dT%H%M%S%fZ")
        segment = f"{dotted_time}{span_id}"
        orders[span_id] = f"{orders[parent_id]}.{segment}" if parent_id else segment
        payload.append({
            "id": span_id, "trace_id": start["trace_id"], "parent_run_id": parent_id,
            "dotted_order": orders[span_id], "run_type": {"model": "llm", "tool": "tool"}.get(start["kind"], "chain"),
            "name": start["name"] if parent_id else name, "session_name": project, "tags": tags,
            "start_time": start["timestamp"], "end_time": end["timestamp"], "inputs": {},
            "outputs": end["metadata"],
            "extra": {"metadata": {**start["metadata"], "events": span_events.get(span_id, [])}},
        })
    # 显式指定 HTTPS 目的地与请求体，避免继承 SDK 的环境 Metadata、默认回调或代理重定向。
    with Session() as session:
        session.trust_env = False
        client = Client(api_url="https://api.smith.langchain.com", api_key=key, workspace_id="",
                        session=session, retry_config=Retry(total=0), timeout_ms=1500,
                        auto_batch_tracing=False, tracing_mode="langsmith", tracing_sampling_rate=1.0)
        response = client.request_with_retries(
            "POST", "/runs/batch", request_kwargs={
                "json": {"post": payload, "patch": []}, "allow_redirects": False,
            }, stop_after_attempt=1,
        )
    return "sent" if 200 <= response.status_code < 300 else "failed"
