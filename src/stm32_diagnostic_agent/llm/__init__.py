"""同步 LLM 调用入口；保留完整 AIMessage，不实现工具执行或 Agent Loop。"""

from stm32_diagnostic_agent.llm.client import LLMClient, create_chat_model

__all__ = ["LLMClient", "create_chat_model"]
