"""通过应用侧客户端演示本地 MCP 发现和调用。"""

import argparse
import asyncio
import json
from pathlib import Path
import sys

from stm32_diagnostic_agent.mcp_client.client import ClientError, HTTPConfig, MCPClient, StdioConfig


async def demonstrate(config: StdioConfig | HTTPConfig, connect_timeout: float, call_timeout: float) -> None:
    """显示实际协议发现、工具 Schema、模拟电压、快照与提示词结果。"""
    async with MCPClient(config, connect_timeout=connect_timeout, call_timeout=call_timeout) as client:
        tools = await client.list_tools()
        info = client.server_info
        voltage = await client.call_tool("read_voltage", {"device_id": "SIM-002"})
        if voltage.is_error:
            raise ClientError("模拟电压工具返回失败。")
        snapshot = await client.read_resource("stm32://devices/SIM-002/snapshot")
        prompt = await client.get_prompt(
            "diagnose_device", {"device_id": "SIM-002", "symptom": "上电后偶发无输出"},
        )
        data = {
            "server_info": (
                info.implementation.model_dump(mode="json", by_alias=True) if info.implementation else None
            ),
            "protocol_version": info.protocol_version,
            "capabilities": info.capabilities.model_dump(mode="json", by_alias=True, exclude_none=True),
            "tools": [tool.model_dump(mode="json", by_alias=True, exclude_none=True) for tool in tools],
            "voltage": voltage.model_dump(mode="json", by_alias=True, exclude_none=True),
            "snapshot": snapshot.model_dump(mode="json", by_alias=True, exclude_none=True),
            "prompt": prompt.model_dump(mode="json", by_alias=True, exclude_none=True),
        }
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main() -> int:
    """解析演示参数，失败时只输出已脱敏的错误说明。"""
    parser = argparse.ArgumentParser(description="验证本机 STM32 诊断 MCP 连接")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--url", default="http://127.0.0.1:8000/mcp", help="MCP HTTP 端点")
    parser.add_argument("--cwd", type=Path, help="stdio Server 工作目录")
    parser.add_argument("--connect-timeout", type=float, default=15)
    parser.add_argument("--call-timeout", type=float, default=10)
    args = parser.parse_args()
    try:
        config = StdioConfig(cwd=args.cwd) if args.transport == "stdio" else HTTPConfig(args.url)
        asyncio.run(demonstrate(config, args.connect_timeout, args.call_timeout))
    except (ClientError, ValueError) as error:
        print(f"MCP 客户端失败：{error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
