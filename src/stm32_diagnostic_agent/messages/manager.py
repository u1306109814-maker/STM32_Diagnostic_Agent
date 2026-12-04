"""管理单个会话的 LangChain 消息及工具结果关联；仅使用内存列表，不负责调用模型。"""

from typing import Literal

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage


class MessageManager:
    """保存一个会话的消息；实例独立，不支持并发写入。

    保留传入的完整消息对象。调用方应将已保存消息视为只读；获取历史仅复制列表，
    不深拷贝消息。工具结果只接受最近一批尚未完成的有效 tool_calls 对应 ID。
    """

    def __init__(self, system_message: str | SystemMessage) -> None:
        """以系统文本或 SystemMessage 初始化独立历史；非法类型或空系统文本时报错。"""
        if isinstance(system_message, str):
            if not system_message.strip():
                raise ValueError("系统消息不能为空")
            system_message = SystemMessage(content=system_message)
        elif not isinstance(system_message, SystemMessage):
            raise TypeError("system_message 必须是字符串或 SystemMessage")
        self._system_message = system_message
        self._messages: list[BaseMessage] = [system_message]
        self._pending_tool_calls: dict[str, str] = {}

    def add_user_message(self, content: str) -> HumanMessage:
        """追加非空用户文本并返回 HumanMessage；有待完成工具请求时拒绝写入。"""
        if not isinstance(content, str):
            raise TypeError("用户消息必须是字符串")
        if not content.strip():
            raise ValueError("用户消息不能为空")
        if self._pending_tool_calls:
            raise ValueError("工具结果尚未补齐，不能添加用户消息")
        message = HumanMessage(content=content)
        self._messages.append(message)
        return message

    def add_ai_message(self, message: AIMessage, *, acknowledge_invalid_calls: bool = False) -> None:
        """原样保存完整 AIMessage，无返回值；检查工具 ID 非空且在本批次中唯一。

        若上一批工具结果未补齐或本次有效 tool_calls 缺少可关联 ID，抛出异常，
        不修改历史。默认仅跟踪有效调用。Agent 可显式确认解析失败的请求，
        前提是它们仍有可回传的 ID、名称和原始参数字符串。
        """
        if not isinstance(message, AIMessage):
            raise TypeError("模型消息必须是完整 AIMessage，不能只传 content")
        if self._pending_tool_calls:
            raise ValueError("工具结果尚未补齐，不能添加模型消息")
        pending = {}
        calls = [*message.tool_calls]
        if acknowledge_invalid_calls:
            for call in message.invalid_tool_calls:
                if not call.get("name") or not isinstance(call.get("args"), str):
                    raise ValueError("解析失败的工具请求缺少可回传的名称或原始参数")
            calls.extend(message.invalid_tool_calls)
        for call in calls:
            call_id = call.get("id")
            if not isinstance(call_id, str) or not call_id.strip():
                raise ValueError("工具调用必须包含非空的 id")
            if call_id in pending:
                raise ValueError("同一模型消息的工具调用 id 不能重复")
            pending[call_id] = call["name"]
        self._messages.append(message)
        self._pending_tool_calls = pending

    def add_tool_result(
        self, content: str, *, tool_call_id: str, status: Literal["success", "error"] = "success",
    ) -> ToolMessage:
        """按当前待完成 ID 添加工具结果，返回带关联 ID 和工具名的 ToolMessage。

        允许空结果文本；未知、已完成或属于其他会话的 ID 均拒绝写入。
        结果可按任意顺序补齐，本接口只保存结果，不实际执行任何工具。
        """
        if not isinstance(content, str):
            raise TypeError("工具结果必须是字符串")
        if not isinstance(tool_call_id, str):
            raise TypeError("tool_call_id 必须是字符串")
        if tool_call_id not in self._pending_tool_calls:
            raise ValueError("tool_call_id 不对应当前待完成的工具调用")
        message = ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            name=self._pending_tool_calls[tool_call_id],
            status=status,
        )
        self._messages.append(message)
        del self._pending_tool_calls[tool_call_id]
        return message

    def get_messages(self) -> list[BaseMessage]:
        """返回按时间排序的完整历史列表浅拷贝；消息对象保持原样，应视为只读。"""
        return self._messages.copy()

    def clear_history(self) -> None:
        """清空用户、模型及工具消息和待完成关联，仅保留最初系统消息；无返回值。"""
        self._messages = [self._system_message]
        self._pending_tool_calls.clear()
