"""运行单任务 Agent CLI，输出摘要、调用轨迹和检索来源。"""

import argparse
import json
import logging
from collections.abc import Sequence
from dataclasses import asdict

from langchain_core.messages import ToolMessage

from stm32_diagnostic_agent.agent import AgentLoop
from stm32_diagnostic_agent.config import load_execution_settings, load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.tools.catalog import create_tool_registry


def _tool_summary(message: ToolMessage) -> dict:
    """展示已有工具的结果状态、模拟读数或资料位置，不输出自由文本正文。"""
    data = json.loads(message.content)
    summary = {"call_id": message.tool_call_id, "status": message.status}
    for key in ("status", "code", "simulated", "device_state", "temperature_c", "voltage_v",
                "fault_code", "unit", "rerank_status", "rerank_error_code", "used_chars",
                "kind", "original_type", "http_status", "rerank_error_kind", "rerank_http_status"):
        if key in data:
            summary["result_status" if key == "status" else key] = data[key]
    if "results" in data:
        summary["sources"] = [
            {"chunk_id": row["hit"]["chunk_id"], **{
                key: value for key, value in row["hit"]["metadata"].items()
                if key in ("source", "page", "section_path", "start_line", "end_line")
            }}
            for row in data["results"]
        ]
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    """读取任务及上限，执行真实模型联调并输出结构化摘要。"""
    parser = argparse.ArgumentParser(description="运行模拟设备 Agent 工具调用闭环")
    parser.add_argument("task")
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=16)
    parser.add_argument("--verbose", action="store_true", help="在标准错误显示执行过程")
    args = parser.parse_args(argv)
    if args.verbose:
        # 仅启用 Agent 自身日志，避免开启 HTTP 客户端的调试输出。
        agent_logger = logging.getLogger("stm32_diagnostic_agent.agent.loop")
        handler = logging.StreamHandler()
        previous_level = agent_logger.level
        agent_logger.setLevel(logging.INFO)
        agent_logger.addHandler(handler)
    try:
        runner = AgentLoop(
            LLMClient(load_settings()), create_tool_registry(),
            max_rounds=args.max_rounds, max_tool_calls=args.max_tool_calls,
            execution_settings=load_execution_settings(),
        )
        result = runner.run(args.task)
    except (ConfigurationError, LLMError, ValueError) as error:
        print(json.dumps({"status": "failed", "error_message": str(error)}, ensure_ascii=False))
        return 1
    finally:
        if args.verbose:
            agent_logger.removeHandler(handler)
            agent_logger.setLevel(previous_level)
    fields = {
        "status": result.status, "answer": result.answer, "model_rounds": result.model_rounds,
        "tool_calls": result.tool_calls, "trace": [asdict(item) for item in result.trace],
        "error_code": result.error_code, "error_message": result.error_message,
        "error_kind": result.error_kind, "original_error_type": result.original_error_type,
        "http_status": result.http_status, "elapsed_seconds": result.elapsed_seconds,
        "model_request_attempts": result.model_request_attempts, "request_attempts": result.request_attempts,
        "retry_attempts": result.retry_attempts, "retry_events": [asdict(event) for event in result.retry_events],
        "tool_results": [_tool_summary(message) for message in result.messages if isinstance(message, ToolMessage)],
    }
    print(json.dumps(fields, ensure_ascii=False, indent=2))
    return int(result.status != "completed")


if __name__ == "__main__":
    raise SystemExit(main())
