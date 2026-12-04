"""运行单任务 Agent 并输出格式化诊断 JSON。"""

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from stm32_diagnostic_agent.agent.loop import AgentLoop
from stm32_diagnostic_agent.agent.report import DiagnosisReporter
from stm32_diagnostic_agent.config import load_execution_settings, load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.execution import Execution, execution_scope
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.tools.catalog import create_tool_registry


def main(argv: Sequence[str] | None = None) -> int:
    """执行一次 Agent 任务，再用同一模型客户端生成报告。"""
    parser = argparse.ArgumentParser(description="输出模拟设备的结构化诊断 JSON")
    parser.add_argument("task", help="模拟设备诊断任务")
    parser.add_argument("--structured-method", choices=("json_mode", "function_calling"), default="json_mode")
    parser.add_argument("--max-rounds", type=int, default=8)
    parser.add_argument("--max-tool-calls", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        llm = LLMClient(load_settings())
        execution = Execution(load_execution_settings())
        loop = AgentLoop(llm, create_tool_registry(), max_rounds=args.max_rounds, max_tool_calls=args.max_tool_calls,
                         execution_settings=execution.settings)
        with execution_scope(execution):
            result = loop.run(args.task)
            report = DiagnosisReporter(llm, method=args.structured_method).generate(result)
    except (ConfigurationError, LLMError, ValueError):
        print(json.dumps({"status": "failed", "error_code": "diagnosis_setup"}, indent=2))
        return 1
    payload = report.model_dump(mode="json")
    payload["execution"] = {
        "model_rounds": result.model_rounds, "report_model_calls": execution.report_model_calls,
        "model_request_attempts": execution.model_request_attempts,
        "request_attempts": execution.request_attempts, "tool_calls": result.tool_calls,
        "retry_attempts": len(execution.retries), "retry_events": [asdict(event) for event in execution.retries],
        "trace": [asdict(event) for event in result.trace],
        "elapsed_seconds": execution.clock() - execution.started,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return {"completed": 0, "partial": 2, "failed": 1, "limit_reached": 1}[report.status]


if __name__ == "__main__":
    raise SystemExit(main())
