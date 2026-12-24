"""Redis fixed-window rate limiter for high-cost task submissions."""
from __future__ import annotations

from dataclasses import dataclass
import math

import redis
from redis.exceptions import RedisError
from redis.backoff import NoBackoff
from redis.retry import Retry

_FIXED_WINDOW_LUA = """
local current = redis.call('INCR', KEYS[1])
if current == 1 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
end
local ttl = redis.call('TTL', KEYS[1])
if ttl < 0 then
    redis.call('EXPIRE', KEYS[1], ARGV[1])
    ttl = tonumber(ARGV[1])
end
return {current, ttl}
"""


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    allowed: bool
    current: int
    limit: int
    retry_after: int


class RateLimiterUnavailable(RuntimeError):
    """Raised when Redis cannot enforce the submission rate limit."""


class FixedWindowRateLimiter:
    """Bounded-pool Redis fixed-window rate limiter shared across HTTP workers."""

    def __init__(
        self,
        redis_url: str,
        *,
        limit: int = 10,
        window_seconds: int = 60,
        namespace: str = "stm32",
        max_connections: int = 16,
        socket_timeout: float = 1.5,
        socket_connect_timeout: float = 1.5,
    ) -> None:
        if limit < 1 or window_seconds < 1:
            raise ValueError("limit and window_seconds must be positive")
        self.limit = limit
        self.window_seconds = window_seconds
        self.namespace = namespace
        self._pool = redis.ConnectionPool.from_url(
            redis_url,
            max_connections=max_connections,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_connect_timeout,
            retry=Retry(NoBackoff(), 0),
            decode_responses=False,
        )
        self._client = redis.Redis(connection_pool=self._pool)
        self._script = self._client.register_script(_FIXED_WINDOW_LUA)

    def check(self, user_id: str) -> RateLimitResult:
        """Atomically increment and check the user's fixed-window counter."""
        key = f"{self.namespace}:rl:submit:{user_id}"
        try:
            raw = self._script(keys=[key], args=[self.window_seconds])
            current = int(raw[0])
            ttl = int(raw[1])
        except (RedisError, OSError, ValueError, TypeError, IndexError) as exc:
            raise RateLimiterUnavailable("rate_limiter_unavailable") from exc
        retry_after = max(1, min(self.window_seconds, math.ceil(ttl)))
        return RateLimitResult(
            allowed=current <= self.limit,
            current=current,
            limit=self.limit,
            retry_after=retry_after,
        )

    def is_ready(self) -> bool:
        try:
            return bool(self._client.ping())
        except (RedisError, OSError):
            return False

    def close(self) -> None:
        try:
            self._client.close()
        finally:
            self._pool.disconnect()
