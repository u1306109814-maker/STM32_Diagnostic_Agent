"""以固定名称管理已注册的 LangChain 工具。"""

import re

from langchain_core.tools import BaseTool

_NAME = re.compile(r"[a-z][a-z0-9_]{0,63}")


class ToolRegistry:
    """单个工具白名单，按注册顺序返回工具。"""

    def __init__(self) -> None:
        """创建空的注册表。"""
        self._tools: dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """注册一个 LangChain 工具，拒绝非法名称或重名。"""
        if not isinstance(tool, BaseTool):
            raise TypeError("只能注册 LangChain BaseTool")
        if not _NAME.fullmatch(tool.name):
            raise ValueError("工具名必须以小写字母开头，仅含小写字母、数字和下划线，最多 64 字符")
        if self.contains(tool.name):
            raise ValueError(f"工具已注册：{tool.name}")
        self._tools[tool.name] = tool

    def get(self, name: str) -> BaseTool:
        """按精确名称查找，未注册时抛出 KeyError。"""
        if not self.contains(name):
            raise KeyError("工具未注册")
        return self._tools[name]

    def contains(self, name: str) -> bool:
        """检查名称是否已注册。"""
        return name in self._tools

    def remove(self, name: str) -> BaseTool:
        """移除并返回指定工具，未注册时抛出 KeyError。"""
        tool = self.get(name)
        del self._tools[name]
        return tool

    def list_tools(self) -> list[BaseTool]:
        """返回可交给 bind_tools 的工具列表副本。"""
        return list(self._tools.values())
