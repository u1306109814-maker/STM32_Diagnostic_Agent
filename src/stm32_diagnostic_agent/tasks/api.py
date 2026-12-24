
"""Minimal HTTP host. The mounting application supplies a trusted identity."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, asynccontextmanager
import hmac
import os
import time
import logging
from collections import Counter
from functools import partial
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, StringConstraints, field_validator
from sqlalchemy.exc import SQLAlchemyError

from stm32_diagnostic_agent.config import load_execution_settings, load_settings
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.tasks.database import Repository, TaskError
from stm32_diagnostic_agent.tasks.events import HEARTBEAT, RETRY, TERMINAL_STATUSES, encode_event, parse_cursor
from stm32_diagnostic_agent.tasks.runtime import Runtime
from stm32_diagnostic_agent.tasks.middleware import RequestTelemetry
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.workflow import build_agent_workflow


class Submit(BaseModel):
    model_config = ConfigDict(extra="forbid")
    thread_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")]
    device_id: str | None = None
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


logger = logging.getLogger(__name__)


def create_app(dsn, identity, workflow_factory, *, side_effect_tools=frozenset(), redis_url=None, test_write_tools=frozenset(), memory_enabled=False):
    secure = redis_url is not None
    if secure and not redis_url:
        raise ValueError("Redis URL required")
    @asynccontextmanager
    async def lifespan(app):
        repo = Repository(dsn, secure_mode=secure)
        limiter = runtime = read_pool = None
        resources = ExitStack()
        resources.callback(repo.engine.dispose)
        try:
            if secure:
                from stm32_diagnostic_agent.tasks.rate_limit import FixedWindowRateLimiter
                limiter = FixedWindowRateLimiter(redis_url)
                resources.callback(limiter.close)
            app.state.limiter = limiter
            store = None
            if memory_enabled:
                if not secure:
                    raise ValueError("memory requires the secure task service")
                from stm32_diagnostic_agent.tasks.memory_store import open_memory_store
                store = resources.enter_context(open_memory_store(dsn))
            app.state.memory_store = store
            factory = (lambda saver: workflow_factory(saver, store=store)) if store is not None else workflow_factory
            runtime = Runtime(repo, dsn, factory, side_effect_tools=side_effect_tools, test_write_tools=test_write_tools)
            app.state.tasks = TaskService(repo)
            read_pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="agent-sse-query")
            resources.callback(read_pool.shutdown)
            app.state.event_pool = read_pool
            app.state.event_slots = asyncio.Semaphore(2)
            app.state.runtime = runtime
            runtime.start()
            logger.info("worker_started worker_id=%s slots=%s", runtime.worker, runtime.slots)
            yield
        finally:
            def shutdown():
                try:
                    if runtime is not None and runtime.thread.ident is not None:
                        runtime.close()
                finally:
                    resources.close()
                    app.state.memory_store = None
                    if runtime is not None:
                        logger.info("worker_closed worker_id=%s", runtime.worker)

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
    app.state.metrics = Counter()
    app.add_middleware(RequestTelemetry)

    @app.get("/health/live")
    def live():
        return {"status": "live"}

    @app.get("/health/ready")
    def ready():
        runtime = getattr(app.state, "runtime", None)
        if runtime is None or not runtime.thread.is_alive() or runtime.shutdown.is_set():
            return JSONResponse({"status": "unavailable", "runtime": "unavailable"}, status_code=503)
        try:
            database_ready = runtime.repo.is_ready()
        except SQLAlchemyError:
            database_ready = False
        if not database_ready:
            return JSONResponse({"status": "unavailable", "postgresql": "unavailable"}, status_code=503)
        limiter = app.state.limiter
        if limiter is not None and not limiter.is_ready():
            return {"status": "degraded", "redis": "unavailable", "submit": "unavailable"}
        return {"status": "ready"}

    @app.get("/metrics")
    def metrics(owner: Annotated[object, Depends(identity)]):
        user = caller(owner)
        if secure:
            try:
                with app.state.tasks.repo.session() as session:
                    account = app.state.tasks.repo._get_user(session, user)
            except SQLAlchemyError:
                raise HTTPException(503, "task_storage_unavailable") from None
            if not account or not account["enabled"] or account["role"] != "admin":
                raise HTTPException(403, "metrics_forbidden")
        runtime = app.state.runtime
        return {"scope": "worker", "slots": runtime.slots, "slots_used": runtime.active_count,
                "tasks_finished": runtime.finished_count, "result_recoveries": runtime.recovery_count,
                **{key: app.state.metrics[key] for key in (
                    "http_requests", "http_errors", "http_exceptions", "http_duration_seconds_sum",
                    "sse_active", "sse_errors", "rate_limit_rejected",
                )}}

    def caller(identity):
        if not secure:
            return identity
        if time.time() >= identity.expires_at:
            raise HTTPException(401, "invalid_token")
        return identity.user_id

    def call(method, *args, **kwargs):
        service = app.state.tasks
        try:
            result = getattr(service.repo, method)(*args, **kwargs)
            return result if method == "get_approval" else service.project(result)
        except TaskError as error:
            code = str(error)
            status = 404 if code == "not_found" else 403 if any(x in code for x in ("denied", "disabled", "forbidden", "revoked")) else 409
            raise HTTPException(status, code) from None
        except SQLAlchemyError:
            raise HTTPException(503, "task_storage_unavailable") from None

    @app.post("/tasks", status_code=202)
    def submit(body: Submit, request: Request, owner: Annotated[object, Depends(identity)],
               key: Annotated[str, Header(alias="Idempotency-Key", min_length=1, max_length=200)]):
        user = caller(owner)
        if secure:
            from stm32_diagnostic_agent.tasks.rate_limit import RateLimiterUnavailable
            try:
                quota = app.state.limiter.check(user)
            except RateLimiterUnavailable:
                raise HTTPException(503, "rate_limiter_unavailable") from None
            if not quota.allowed:
                request.state.rate_limit_rejected = True
                raise HTTPException(429, "rate_limited", headers={"Retry-After": str(quota.retry_after)})
        elif body.device_id is not None:
            raise HTTPException(422, "device_requires_secure_mode")
        result = call("submit", user, body.thread_id, key, body.query, device_id=body.device_id)
        request.state.task_id = result["task_id"]
        return result

    @app.get("/tasks/{task_id}")
    def get(task_id: str, owner: Annotated[object, Depends(identity)]):
        return call("get", caller(owner), task_id)

    @app.post("/tasks/{task_id}/cancel", status_code=202)
    def cancel(task_id: str, request: Request, owner: Annotated[object, Depends(identity)]):
        result = call("request", caller(owner), task_id)
        request.state.task_id = result["task_id"]
        return result

    @app.post("/tasks/{task_id}/approvals/{approval_id}", status_code=202)
    def decide(task_id: str, approval_id: str, body: Decision, request: Request,
               owner: Annotated[object, Depends(identity)]):
        result = call("request", caller(owner), task_id, approval_id=approval_id, decision=body.decision)
        request.state.task_id = result["task_id"]
        return result

    @app.get("/tasks/{task_id}/approvals/{approval_id}")
    def approval(task_id: str, approval_id: str, owner: Annotated[object, Depends(identity)]):
        return call("get_approval", caller(owner), task_id, approval_id)

    async def read_events(owner, task_id, cursor, *, validate=False, access_only=False):
        loop = asyncio.get_running_loop()
        slots = app.state.event_slots
        await slots.acquire()
        try:
            repo = app.state.tasks.repo
            operation = partial(repo.check_event_access, owner, task_id) if access_only else partial(
                repo.read_events, owner, task_id, cursor, validate=validate,
            )
            query = loop.run_in_executor(app.state.event_pool, operation)
        except BaseException:
            slots.release()
            raise
        # Stream cancellation must not release a slot while the query still runs.
        query.add_done_callback(lambda _: slots.release())
        return await asyncio.shield(query)

    @app.get("/tasks/{task_id}/events")
    async def events(task_id: str, owner: Annotated[object, Depends(identity)],
                     after: str | None = None,
                     last_event_id: Annotated[str | None, Header(alias="Last-Event-ID")] = None):
        user = caller(owner)
        try:
            cursor = parse_cursor(last_event_id, after)
            status, batch = await read_events(user, task_id, cursor, validate=True)
        except ValueError as error:
            if isinstance(error, TaskError) and str(error) == "not_found":
                raise HTTPException(404, "not_found") from None
            if isinstance(error, TaskError) and str(error) == "access_revoked":
                raise HTTPException(403, "access_revoked") from None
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
                if secure and time.time() >= owner.expires_at:
                    return
                for item in items:
                    if secure:
                        try:
                            await read_events(user, task_id, position, access_only=True)
                        except (SQLAlchemyError, TaskError):
                            return
                        if time.time() >= owner.expires_at:
                            return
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
                    current, items = await read_events(user, task_id, position)
                except (SQLAlchemyError, TaskError):
                    # The client can reconnect at its last successfully delivered ID.
                    app.state.metrics["sse_errors"] += 1
                    return

        return StreamingResponse(stream(), media_type="text/event-stream", headers={
            "Cache-Control": "no-cache", "X-Accel-Buffering": "no",
        })

    return app


def create_secure_app():
    """JWT-backed multi-user service."""
    from stm32_diagnostic_agent.tasks.auth import JWTSettings, build_jwt_dependency

    identity = build_jwt_dependency(JWTSettings.from_env())
    return create_app(os.environ["STM32_TASK_DSN"], identity, _workflow_factory,
                      redis_url=os.environ["STM32_TASK_REDIS_URL"], memory_enabled=os.getenv("STM32_TASK_MEMORY") == "1")


def create_local_app():
    """Single fixed local identity, authenticated by a server-configured token."""
    secret = os.environ["STM32_TASK_LOCAL_TOKEN"]
    if not secret:
        raise ValueError("STM32_TASK_LOCAL_TOKEN must be nonempty")

    def identity(authorization: Annotated[str, Header()] = ""):
        if not hmac.compare_digest(authorization.encode(), f"Bearer {secret}".encode()):
            raise HTTPException(401, "unauthorized")
        return "local-diagnostic-user"

    return create_app(os.environ["STM32_TASK_DSN"], identity, _workflow_factory)


def _workflow_factory(saver, *, store=None):
    mcp_config = None
    name = "read_voltage"
    if os.getenv("STM32_TASK_MCP") == "stdio":
        from stm32_diagnostic_agent.mcp_client import StdioConfig

        mcp_config = StdioConfig()
        name = "mcp_device__read_voltage"
    return build_agent_workflow(
        LLMClient(load_settings()), create_tool_registry(), checkpointer=saver, store=store,
        approval_tools=frozenset({name}), execution_settings=load_execution_settings(),
        skills_enabled=os.getenv("STM32_TASK_SKILLS") == "1", mcp_config=mcp_config,
    )
