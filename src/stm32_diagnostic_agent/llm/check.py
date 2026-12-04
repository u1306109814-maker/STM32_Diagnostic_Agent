"""真实 API 连通性入口；仅显式运行本模块时请求模型，不属于默认 pytest。"""

from langchain_core.messages import HumanMessage, SystemMessage

from stm32_diagnostic_agent.config import load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.llm import LLMClient


def main() -> int:
    """读取当前目录 .env 并发送一次简单连通性请求；成功返回 0，失败返回 1。

    不接收参数，不输出配置、请求/响应正文或原始异常；可能产生模型调用费用。
    """
    try:
        client = LLMClient(load_settings())
        client.invoke([
            SystemMessage(content="这是 API 连通性检查，请简短回答。"),
            HumanMessage(content="请回复：连接成功。"),
        ])
    except (ConfigurationError, LLMError) as error:
        print(f"连通性检查失败：{error}")
        return 1
    print("连通性检查成功：已收到 AIMessage。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
