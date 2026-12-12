"""管理本地会话保存器，校验 Thread ID、历史协议与查询输出。"""

import re
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from threading import Lock

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import StateSnapshot

from stm32_diagnostic_agent.agent.loop import ToolTrace
from stm32_diagnostic_agent.rag.context import SourceReference
from stm32_diagnostic_agent.workflow.observability import NODE_NAMES, safe_outcome

DEFAULT_DB = Path("data/checkpoints/agent.sqlite3")
_THREAD = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")
_TERMINAL = {"completed", "insufficient", "budget_exhausted", "timed_out", "failed", "rejected"}


class CheckpointError(ValueError):
    """带安全错误码的本地持久化错误。"""

    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


# 同进程的工作流共享准入记录，包括通过不同 SQLite 连接访问同一文件的实例。
_active_threads: set[str] = set()
_admission_lock = Lock()


@contextmanager
def admit_thread(thread_id: str) -> Iterator[None]:
    """按已校验的会话 ID 拒绝并发写入。仅登记和清理时持锁，图执行期间不持锁。"""
    with _admission_lock:
        if thread_id in _active_threads:
            raise CheckpointError("thread_busy")
        _active_threads.add(thread_id)
    try:
        yield
    finally:
        with _admission_lock:
            _active_threads.remove(thread_id)


def thread_config(config: RunnableConfig | None) -> RunnableConfig:
    """校验会话入口，仅允许访问默认命名空间中最新的检查点。"""
    options = (config or {}).get("configurable", {})
    if not isinstance(options, dict):
        raise CheckpointError("invalid_checkpoint_config")
    thread_id = options.get("thread_id")
    if not isinstance(thread_id, str) or not _THREAD.fullmatch(thread_id):
        raise CheckpointError("invalid_thread_id")
    if set(options) - {"thread_id", "checkpoint_ns"} or options.get("checkpoint_ns", "") != "":
        raise CheckpointError("invalid_checkpoint_config")
    return {**(config or {}), "configurable": {"thread_id": thread_id}}


@contextmanager
def open_checkpointer(mode: str = "none", db_path: str | Path | None = None, *,
                      create: bool = True) -> Iterator[BaseCheckpointSaver | None]:
    """为一个图生命周期创建保存器。仅 SQLite 模式接受本地 .sqlite3 路径。"""
    if mode not in {"none", "memory", "sqlite"} or db_path is not None and mode != "sqlite":
        raise CheckpointError("invalid_checkpoint_config")
    if mode == "none":
        yield None
        return
    serde = JsonPlusSerializer(
        pickle_fallback=False,
        allowed_msgpack_modules=[(cls.__module__, cls.__name__) for cls in (ToolTrace, SourceReference)],
    )
    if mode == "memory":
        yield InMemorySaver(serde=serde)
        return
    try:
        path = DEFAULT_DB if db_path is None else Path(db_path)
        if path.suffix.lower() != ".sqlite3" or str(path).startswith(("//", "\\\\")):
            raise CheckpointError("invalid_checkpoint_db")
        path = path.resolve()
        if path.suffix.lower() != ".sqlite3" or str(path).startswith(("//", "\\\\")):
            raise CheckpointError("invalid_checkpoint_db")
        if create:
            path.parent.mkdir(parents=True, exist_ok=True)
        elif not path.is_file():
            raise CheckpointError("checkpoint_db_missing")
        # SQLite 的 sync saver 会在图的工作线程中使用同一连接。
        connection = sqlite3.connect(
            f"{path.as_uri()}?mode={'rwc' if create else 'rw'}", uri=True, check_same_thread=False,
        )
    except (OSError, RuntimeError, sqlite3.Error):
        raise CheckpointError("checkpoint_storage") from None
    except CheckpointError:
        raise
    except ValueError:
        raise CheckpointError("invalid_checkpoint_db") from None
    with closing(connection):
        yield SqliteSaver(connection, serde=serde)


def _closed_messages(messages: Sequence[BaseMessage]) -> bool:
    """验证每个工具请求都有同名且同 ID 的回执，且回执之间没有插入其他消息。"""
    pending: dict[str, str] = {}
    seen: set[str] = set()
    for message in messages:
        if isinstance(message, ToolMessage):
            if message.tool_call_id not in pending or pending.pop(message.tool_call_id) != message.name:
                return False
        elif pending:
            return False
        elif isinstance(message, AIMessage):
            if message.invalid_tool_calls:
                return False
            for call in message.tool_calls:
                call_id = call.get("id")
                if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
                    return False
                pending[call_id] = call["name"]
                seen.add(call_id)
    return not pending


def require_closed_thread(snapshot: StateSnapshot) -> None:
    """在写入新问题前验证最近一轮已进入终态且消息链可继续。"""
    if snapshot.created_at is None and not snapshot.values and not snapshot.next:
        return
    if snapshot.values.get("status") == "pending_approval" and snapshot.interrupts:
        raise CheckpointError("pending_approval")
    messages = snapshot.values.get("messages", [])
    if (snapshot.next or snapshot.values.get("status") not in _TERMINAL
            or not messages or not isinstance(messages[0], SystemMessage)
            or sum(isinstance(message, SystemMessage) for message in messages) != 1
            or not any(isinstance(message, HumanMessage) for message in messages)
            or not _closed_messages(messages)):
        raise CheckpointError("checkpoint_incomplete")


def checkpoint_summary(snapshot: StateSnapshot, thread_id: str) -> dict:
    """为 CLI 投影当前或历史检查点，避免输出问题、消息或运行时配置。"""
    values = snapshot.values
    return {
        "thread_id": thread_id,
        "checkpoint_id": snapshot.config.get("configurable", {}).get("checkpoint_id"),
        "created_at": snapshot.created_at,
        "status": safe_outcome(values)["status"] if "status" in values else None,
        "message_count": len(values.get("messages", [])),
        "visited_nodes": [name for name in values.get("visited_nodes", []) if name in NODE_NAMES],
        "next_nodes": [name for name in snapshot.next if name in NODE_NAMES],
        **{key: values[key] for key in ("task_id", "approval_id", "approval_status") if values.get(key)},
    }
