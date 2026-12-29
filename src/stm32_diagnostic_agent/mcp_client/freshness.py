"""Temporal validity for structured MCP readings; receipt is not sampling."""
from datetime import datetime, timezone

from stm32_diagnostic_agent.exceptions import RequestError


TTL_SECONDS = {"read_voltage": 30, "read_temperature": 30, "get_device_status": 60, "get_fault_code": 60}


def reading_freshness(name, sampled_at, *, now=None):
    now = now or datetime.now(timezone.utc)
    ttl = TTL_SECONDS[name]
    result = {"received_at": now.isoformat(), "sampled_at": None, "ttl_seconds": ttl, "status": "unknown"}
    if sampled_at is None:
        return result
    try:
        sample = datetime.fromisoformat(sampled_at)
        if sample.utcoffset() is None:
            raise ValueError
        age = (now - sample).total_seconds()
        if age < 0:
            raise ValueError
    except (TypeError, ValueError, OverflowError):
        raise RequestError("MCP 采样时间无效", code="mcp_invalid_result") from None
    if age >= ttl:
        raise RequestError("MCP 采样已过期", code="mcp_stale_result")
    result.update(sampled_at=sample.isoformat(), status="fresh")
    return result
