"""创建本阶段允许注册的五个工具。"""

from pathlib import Path

from stm32_diagnostic_agent.tools.devices import create_device_tools
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool
from stm32_diagnostic_agent.tools.registry import ToolRegistry


def create_tool_registry(device_path: str | Path = "data/mock/devices.json") -> ToolRegistry:
    """按固定名单注册工具，创建时只准备描述和参数定义。"""
    registry = ToolRegistry()
    for tool in [*create_device_tools(device_path), create_knowledge_tool()]:
        registry.register(tool)
    return registry
