"""内存消息管理入口；不持久化历史，不执行工具或模型调用。"""

from stm32_diagnostic_agent.messages.manager import MessageManager

__all__ = ["MessageManager"]
