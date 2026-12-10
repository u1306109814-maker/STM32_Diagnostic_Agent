"""通过 stdio 或本机 Streamable HTTP 运行 MCP Server。"""

import argparse
import logging
import sys

from stm32_diagnostic_agent.mcp_server.server import create_server


def main() -> None:
    """解析传输和端口，普通日志写入 stderr，HTTP 仅绑定环回地址。"""
    parser = argparse.ArgumentParser(description="运行 STM32 模拟诊断 MCP Server")
    parser.add_argument("--transport", choices=("stdio", "streamable-http"), default="stdio")
    parser.add_argument("--port", type=int, default=8000, help="HTTP 端口，0 由系统分配")
    args = parser.parse_args()
    if not 0 <= args.port <= 65535:
        parser.error("--port 必须在 0 至 65535 之间")

    logging.basicConfig(stream=sys.stderr)
    server = create_server()
    if args.transport == "stdio":
        server.run(transport="stdio")
    else:
        server.run(
            transport="streamable-http",
            host="127.0.0.1",
            port=args.port,
            json_response=True,
            stateless_http=True,
        )


if __name__ == "__main__":
    main()
