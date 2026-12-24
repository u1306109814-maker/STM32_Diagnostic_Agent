"""Process-local request telemetry with no user-controlled labels."""
import logging
from time import monotonic
from uuid import uuid4

from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)


class RequestTelemetry:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        request_id = uuid4().hex
        state = scope.setdefault("state", {})
        state["request_id"] = request_id
        counters = scope["app"].state.metrics
        started, headers_at, status, stream = monotonic(), None, 500, False
        counters["http_requests"] += 1

        async def respond(message):
            nonlocal headers_at, status, stream
            if message["type"] == "http.response.start":
                headers_at = monotonic()
                status = message["status"]
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"x-request-id"]
                stream = any(k == b"content-type" and v.startswith(b"text/event-stream") for k, v in headers)
                if stream:
                    counters["sse_active"] += 1
                message = {**message, "headers": [*headers, (b"x-request-id", request_id.encode("ascii"))]}
            await send(message)

        try:
            await self.app(scope, receive, respond)
        except Exception:
            counters["http_exceptions"] += 1
            if stream:
                counters["sse_errors"] += 1
            logger.error("http_exception request_id=%s", request_id)
            if headers_at is None:
                await JSONResponse({"detail": "internal_error"}, status_code=500)(scope, receive, respond)
            else:
                raise RuntimeError("http_stream_failed") from None
        finally:
            if stream:
                counters["sse_active"] -= 1
            elapsed = monotonic() - started
            counters["http_duration_seconds_sum"] += elapsed
            if status >= 400:
                counters["http_errors"] += 1
            if state.get("rate_limit_rejected"):
                counters["rate_limit_rejected"] += 1
            logger.info("http request_id=%s task_id=%s method=%s route=%s status=%s headers_ms=%.2f duration_ms=%.2f sse=%s",
                        request_id, state.get("task_id"), scope["method"],
                        getattr(scope.get("route"), "path", "<unmatched>"), status,
                        ((headers_at or monotonic()) - started) * 1000, elapsed * 1000, stream)
