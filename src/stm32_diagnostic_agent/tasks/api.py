
"""Minimal HTTP host. The mounting application supplies a trusted identity."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
import hmac
import os
from functools import partial
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator
from sqlalchemy.exc import SQLAlchemyError

from stm32_diagnostic_agent.config import load_execution_settings, load_settings
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.tasks.database import Repository, TaskError
from stm32_diagnostic_agent.tasks.events import HEARTBEAT, RETRY, TERMINAL_STATUSES, encode_event, parse_cursor
from stm32_diagnostic_agent.tasks.runtime import Runtime
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.workflow import build_agent_workflow


class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
    query: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=16000)]

    @field_validator("query")
    @classmethod
    def reject_nul(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("invalid query character")
        return value


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    decision: Literal["approve", "reject"]


class TaskService:
    def __init__(self, repo):
        self.repo = repo

    @staticmethod
    def project(task):
        return {"task_id": task["id"], "thread_id": task["thread_id"], "status": task["status"],
                "cancel_requested": bool(task["cancel"]), "error": task["error"],
                "result": task["result"] if task["status"] in ("SUCCEEDED", "FAILED", "TIMED_OUT") else None,
                "approval_id": task["approval_id"] if task["status"] == "WAITING_APPROVAL" else None}


def create_app(dsn, identity, workflow_factory, *, side_effect_tools=frozenset()):
    @asynccontextmanager
    async def lifespan(app):
        repo = Repository(dsn)
        runtime = Runtime(repo, dsn, workflow_factory, side_effect_tools=side_effect_tools)
        app.state.tasks = TaskService(repo)
        read_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-sse-query")
        app.state.event_pool = read_pool
        app.state.event_slots = asyncio.Semaphore(2)
        runtime.start()
        try:
            yield
        finally:
            def shutdown():
                runtime.close()
                read_pool.shutdown()
                repo.engine.dispose()

            close = asyncio.create_task(asyncio.to_thread(shutdown))
            cancelled = None
            while not close.done():
                try:
                    await asyncio.shield(close)
                except asyncio.CancelledError as error:
                    cancelled = cancelled or error
            close.result()
            if cancelled is not None:
                raise cancelled

    app = FastAPI(lifespan=lifespan)

    def call(method, *args, **kwargs):
        service = app.state.tasks
        try:
            return service.project(getattr(service.repo, method)(*args, **kwargs))
        except TaskError as error:
            raise HTTPException(404 if str(error) == "not_found" else 409, str(error)) from None
        except SQLAlchemyError:
            raise HTTPException(503, "task_storage_unavailable") from None

    @app.post("/tasks", status_code=202)
    def submit(body: Submit, owner: Annotated[str, Depends(identity)],
               key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200)]):
        return call("submit", owner, body.thread_id, key, body.query)

    @app.get("/tasks/{task_id}")
    def get(task_id: str, owner: Annotated[str, Depends(identity)]):
        return call("get", owner, task_id)

    @app.post("/tasks/{task_id}/cancel", status_code=202)
    def cancel(task_id: str, owner: Annotated[str, Depends(identity)]):
        return call("request", owner, task_id)

    @app.post("/tasks/{task_id}/approvals/{approval_id}", status_code=202)
    def decide(task_id: str, approval_id: str, body: Decision, owner: Annotated[str, Depends(identity)]):
        return call("request", owner, task_id, approval_id=approval_id, decision=body.decision)

    async def read_events(owner, task_id, cursor, *, validate=False):
        loop = asyncio.get_running_loop()
        slots = app.state.event_slots
        await slots.acquire()
        try:
            query = loop.run_in_executor(app.state.event_pool, partial(
                app.state.tasks.repo.read_events, owner, task_id, cursor, validate=validate,
            ))
        except BaseException:
            slots.release()
            raise
        # Stream cancellation must not release a slot while the query still runs.
        query.add_done_callback(lambda _: slots.release())
        return await asyncio.shield(query)

    @app.get("/tasks/{task_id}/events")
    async def events(task_id: str, owner: Annotated[str, Depends(identity)],
                     after: str | None = None,
                     last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None):
        try:
            cursor = parse_cursor(last_event_id, after)
            status, batch = await read_events(owner, task_id, cursor, validate=True)
        except ValueError as error:
            if isinstance(error, TaskError) and str(error) == "not_found":
                raise HTTPException(404, "not_found") from None
            raise HTTPException(400, "invalid_event_cursor") from None
        except SQLAlchemyError:
            raise HTTPException(503, "task_storage_unavailable") from None
        if status in TERMINAL_STATUSES and not batch:
            return Response(status_code=204)

        async def stream():
            current, items, position = status, batch, cursor
            loop = asyncio.get_running_loop()
            last_sent = loop.time()
            yield RETRY
            while True:
                for item in items:
                    yield encode_event(item)
                    position = item["event_id"]
                    last_sent = loop.time()
                if current in TERMINAL_STATUSES and len(items) < 100:
                    return
                if not items:
                    if loop.time() - last_sent >= 15:
                        yield HEARTBEAT
                        last_sent = loop.time()
                    await asyncio.sleep(1)
                try:
                    current, items = await read_events(owner, task_id, position)
                except (SQLAlchemyError, TaskError):
                    # The client can reconnect at its last successfully delivered ID.
                    return

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })

    return app


def create_local_app():
    """Single fixed local identity, authenticated by a server-configured token."""
    secret = os.environ["STM32_TASK_LOCAL_TOKEN"]
    if not secret:
        raise ValueError("STM32_TASK_LOCAL_TOKEN must be nonempty")

    def identity(authorization: Annotated[str, Header()] = ""):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {secret}".encode()):
            raise HTTPException(401, "unauthorized")
        return "local-diagnostic-user"

    def workflow(saver):
        mcp_config = None
        name = "read_voltage"
        if os.getenv("STM32_TASK_MCP") == "stdio":
            from stm32_diagnostic_agent.mcp_client import StdioConfig

            mcp_config = StdioConfig()
            name = "mcp_device__read_voltage"
        return build_agent_workflow(
            LLMClient(load_settings()), create_tool_registry(), checkpointer=saver,
            approval_tools=frozenset({name}), execution_settings=load_execution_settings(),
            skills_enabled=os.getenv("STM32_TASK_SKILLS") == "1", mcp_config=mcp_config,
        )

    return create_app(os.environ["STM32_TASK_DSN"], identity, workflow)
