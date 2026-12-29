from datetime import datetime, timedelta, timezone
import json

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from stm32_diagnostic_agent.context import ContextBuilder
from stm32_diagnostic_agent.exceptions import RequestError
from stm32_diagnostic_agent.mcp_client.freshness import reading_freshness


@pytest.mark.parametrize("name,ttl", [("read_voltage", 30), ("read_temperature", 30),
                                     ("get_device_status", 60), ("get_fault_code", 60)])
def test_tool_specific_ttl(name, ttl):
    now = datetime(2026, 1, 1, tzinfo=timezone.utc)
    sample = now - timedelta(seconds=ttl - 1)
    data = reading_freshness(name, sample.isoformat(), now=now)
    assert data["status"] == "fresh"
    assert data["received_at"] != data["sampled_at"]
    assert data["ttl_seconds"] == ttl
    with pytest.raises(RequestError, match="过期"):
        reading_freshness(name, (now - timedelta(seconds=ttl)).isoformat(), now=now)
    assert reading_freshness(name, None, now=now)["status"] == "unknown"


@pytest.mark.parametrize("sample", ["invalid", "2026-01-01T00:00:00", "2026-01-02T00:00:00+00:00"])
def test_invalid_timestamp(sample):
    with pytest.raises(RequestError, match="采样时间"):
        reading_freshness("read_voltage", sample, now=datetime(2026, 1, 1, tzinfo=timezone.utc))


def test_stale_checkpoint_reply_is_not_reused_as_current_reading():
    sample = datetime(2026, 1, 1, tzinfo=timezone.utc)
    body = {"voltage_v": 3.3, "mcp_source": {"tool": "read_voltage"},
            "freshness": reading_freshness("read_voltage", sample.isoformat(), now=sample)}
    reply = ToolMessage(content=json.dumps(body), tool_call_id="one", name="mcp_device__read_voltage")
    messages = [HumanMessage(content="read"), AIMessage(content="", tool_calls=[
        {"name": "mcp_device__read_voltage", "id": "one", "args": {"device_id": "SIM-002"}}]), reply]
    result = ContextBuilder().build(messages)
    assert json.loads(result.messages[-1].content)["code"] == "mcp_stale_result"
    assert result.messages[-1].tool_call_id == "one"
    assert json.loads(reply.content)["voltage_v"] == 3.3


def test_legacy_checkpoint_reading_has_unknown_time():
    reply = ToolMessage(content=json.dumps({"voltage_v": 3.3, "mcp_source": {"tool": "read_voltage"}}),
                        tool_call_id="one", name="mcp_device__read_voltage")
    result = ContextBuilder().build([HumanMessage(content="read"), AIMessage(content="", tool_calls=[
        {"name": "mcp_device__read_voltage", "id": "one", "args": {"device_id": "SIM-002"}}]), reply])
    freshness = json.loads(result.messages[-1].content)["freshness"]
    assert freshness == {"status": "unknown", "sampled_at": None, "received_at": None}
    assert "freshness" not in json.loads(reply.content)
