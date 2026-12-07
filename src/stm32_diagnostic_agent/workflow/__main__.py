"""通过 Python 模块入口运行一次最小工作流并输出 JSON。"""

import argparse
import json
from collections.abc import Sequence

from stm32_diagnostic_agent.workflow import build_workflow


def main(argv: Sequence[str] | None = None) -> int:
    """读取一个问题并输出最终状态，非法输入由 argparse 以退出码 2 报告。"""
    parser = argparse.ArgumentParser(description="运行 STM32 模拟诊断的最小 LangGraph 工作流")
    parser.add_argument("query", help="需要记录的 STM32 症状")
    args = parser.parse_args(argv)
    try:
        state = build_workflow().invoke({"query": args.query})
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(state, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
