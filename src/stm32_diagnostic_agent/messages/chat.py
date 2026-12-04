"""固定两轮对话入口；显式运行时调用真实 LLM，用于观察当前会话历史传递。"""

from stm32_diagnostic_agent.config import load_settings
from stm32_diagnostic_agent.exceptions import ConfigurationError, LLMError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.messages import MessageManager


def main() -> int:
    """读取当前目录 .env，执行两轮对话并输出回答；成功返回 0，失败返回 1。

    无参数，不绑定工具、不自动重试、不执行 Agent Loop。请求失败时保留已加入的
    用户消息，不伪造模型回答；内存历史随本次进程结束而丢弃。可能产生模型调用费用。
    """
    history = MessageManager("你是 STM32 学习助手。这里只做普通对话，不请求或执行工具。请简短回答。")
    prompts = (
        "请记住：本次会话的模拟设备编号是 DEMO-STM32-01。简短确认即可。",
        "本次会话的模拟设备编号是什么？",
    )
    try:
        client = LLMClient(load_settings())
        for prompt in prompts:
            history.add_user_message(prompt)
            response = client.invoke(history.get_messages())
            history.add_ai_message(response)
            if response.tool_calls or response.invalid_tool_calls:
                print("多轮对话检查停止：模型返回了工具请求，本入口不执行工具。")
                return 1
            print(f"用户：{prompt}")
            print(f"模型：{response.content}")
    except (ConfigurationError, LLMError, ValueError) as error:
        print(f"多轮对话检查失败：{error}")
        return 1
    print(f"多轮对话完成：共 {len(history.get_messages())} 条消息（含系统消息）。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
