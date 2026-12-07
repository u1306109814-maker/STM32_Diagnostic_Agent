"""查看工具定义、手动调用已注册工具，或观测一次 LLM 工具选择。"""

import argparse
import json
import sys
from collections.abc import Sequence

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langsmith import tracing_context
from pydantic import ValidationError

from stm32_diagnostic_agent.config import load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.reranker import RerankError
from stm32_diagnostic_agent.rag.vector_store import VectorStoreError
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.devices import MockDeviceDataError


def main(argv: Sequence[str] | None = None) -> int:
    """解析子命令并输出 JSON，模型选择模式仅检查和展示请求。"""
    parser = argparse.ArgumentParser(description="验证工具定义、注册和模型选择")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("list")
    schema = commands.add_parser("schema")
    schema.add_argument("name", nargs="?")
    call = commands.add_parser("call")
    call.add_argument("name")
    call.add_argument("--args", default="{}", help="工具参数 JSON 对象，- 表示从标准输入读取")
    select = commands.add_parser("select")
    select.add_argument("question")
    args = parser.parse_args(argv)
    registry = create_tool_registry()
    exit_code = 0
    try:
        if args.action == "list":
            output = [{"name": tool.name, "description": tool.description} for tool in registry.list_tools()]
        elif args.action == "schema":
            tools = [registry.get(args.name)] if args.name else registry.list_tools()
            output = [convert_to_openai_tool(tool) for tool in tools]
        elif args.action == "call":
            arguments = json.load(sys.stdin) if args.args == "-" else json.loads(args.args)
            if not isinstance(arguments, dict):
                raise ValueError("工具参数必须为 JSON 对象")
            with tracing_context(enabled=False, parent=False):
                output = registry.get(args.name).invoke(arguments)
        else:
            if not args.question.strip():
                raise ValueError("问题不能为空")
            response = LLMClient(load_settings()).invoke([
                SystemMessage(content="你在验证工具选择。需要模拟设备数据或 STM32 知识资料时，请选择合适的已提供工具。"),
                HumanMessage(content=args.question),
            ], tools=registry.list_tools())
            issues = []
            seen = set()
            for request in response.tool_calls:
                call_id = request.get("id")
                if not isinstance(call_id, str) or not call_id.strip() or call_id in seen:
                    issues.append("invalid_call_id")
                seen.add(call_id)
                if not registry.contains(request["name"]):
                    issues.append("unknown_tool")
                    continue
                try:
                    registry.get(request["name"]).args_schema.model_validate(request["args"])
                except ValidationError:
                    issues.append("invalid_arguments")
            if response.invalid_tool_calls:
                issues.append("unparsed_tool_calls")
            status = "invalid_tool_calls" if issues else ("selected" if response.tool_calls else "no_tool_calls")
            output = {"status": status, "tool_calls": response.tool_calls,
                      "invalid_tool_call_count": len(response.invalid_tool_calls), "issues": issues}
            exit_code = int(status != "selected")
    except (ValidationError, json.JSONDecodeError):
        output, exit_code = {"status": "error", "error": "工具参数 JSON 或字段不符合定义"}, 1
    except KeyError:
        output, exit_code = {"status": "error", "error": "工具未注册"}, 1
    except (ConfigurationError, LLMError, EmbeddingError, RerankError, VectorStoreError,
            MockDeviceDataError, ValueError) as error:
        output, exit_code = {"status": "error", "error": str(error)}, 1
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
