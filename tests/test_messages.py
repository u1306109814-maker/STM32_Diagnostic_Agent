"""离线验证消息顺序、完整对象、工具 ID 关联、历史清理及会话隔离。"""

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from stm32_diagnostic_agent.messages import MessageManager


def tool_request(*ids: str | None) -> AIMessage:
    """按给定 ID 返回模拟工具请求消息，不调用模型或工具。"""
    return AIMessage(content="", tool_calls=[
        {"name": "mock_status", "args": {"device": "mock"}, "id": call_id, "type": "tool_call"}
        for call_id in ids
    ])


def test_initial_system_message():
    """验证文本与 SystemMessage 初始化，并保留传入系统对象及其元数据。"""
    history = MessageManager("系统提示")
    assert isinstance(history.get_messages()[0], SystemMessage)
    system = SystemMessage(content="完整系统消息", additional_kwargs={"local": True})
    assert MessageManager(system).get_messages()[0] is system


@pytest.mark.parametrize("system", [None, 10, HumanMessage(content="wrong")])
def test_invalid_system_type(system):
    """验证错误系统消息类型被拒绝，不发生隐式内容转换。"""
    with pytest.raises(TypeError):
        MessageManager(system)


@pytest.mark.parametrize("system", ["", " \n"])
def test_empty_system_text(system):
    """验证空系统文本被明确拒绝。"""
    with pytest.raises(ValueError, match="不能为空"):
        MessageManager(system)


def test_message_order_and_complete_ai_object():
    """验证四种消息类型及顺序，AIMessage 的工具请求和其他字段全部原样保存。"""
    history = MessageManager("系统")
    human = history.add_user_message("模拟问题")
    response = tool_request("call_1")
    response.id = "mock-message"
    response.response_metadata = {"finish_reason": "tool_calls"}
    response.usage_metadata = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    response.additional_kwargs = {"extra": {"nested": [1, 2]}}
    history.add_ai_message(response)
    tool = history.add_tool_result("模拟执行结果", tool_call_id="call_1")
    history.add_ai_message(AIMessage(content="模拟总结"))
    messages = history.get_messages()
    assert [type(message) for message in messages] == [SystemMessage, HumanMessage, AIMessage, ToolMessage, AIMessage]
    assert messages[1] is human
    assert messages[2] is response
    assert messages[2].tool_calls[0]["id"] == "call_1"
    assert messages[2].additional_kwargs == {"extra": {"nested": [1, 2]}}
    assert messages[2].usage_metadata["total_tokens"] == 5
    assert messages[2].response_metadata["finish_reason"] == "tool_calls"
    assert tool.tool_call_id == "call_1"
    assert tool.name == "mock_status"
    assert tool.content == "模拟执行结果"


def test_history_list_is_a_copy():
    """验证返回列表可修改而不改变内部历史，同时消息对象身份保持不变。"""
    history = MessageManager("系统")
    response = AIMessage(content="模型回答")
    history.add_ai_message(response)
    snapshot = history.get_messages()
    assert snapshot[1] is response
    snapshot.clear()
    assert len(history.get_messages()) == 2


def test_multiple_tool_results_and_pending_order():
    """验证一批多个工具请求可逆序补齐，未补齐前不能插入用户或模型消息。"""
    history = MessageManager("系统")
    history.add_ai_message(tool_request("call_a", "call_b"))
    history.add_tool_result("结果 B", tool_call_id="call_b")
    before = history.get_messages()
    with pytest.raises(ValueError, match="尚未补齐"):
        history.add_user_message("抢先输入")
    with pytest.raises(ValueError, match="尚未补齐"):
        history.add_ai_message(AIMessage(content="抢先回答"))
    assert history.get_messages() == before
    history.add_tool_result("", tool_call_id="call_a")
    history.add_ai_message(AIMessage(content="工具结果齐全"))
    history.add_user_message("下一轮")
    assert len(history.get_messages()) == 6


@pytest.mark.parametrize("call_id", ["", "unknown"])
def test_unmatched_tool_result_is_rejected(call_id):
    """验证不存在关联请求的工具结果不能写入历史。"""
    history = MessageManager("系统")
    history.add_ai_message(tool_request("valid"))
    before = history.get_messages()
    with pytest.raises(ValueError, match="不对应"):
        history.add_tool_result("模拟结果", tool_call_id=call_id)
    assert history.get_messages() == before
    history.add_tool_result("有效结果", tool_call_id="valid")


def test_duplicate_and_late_tool_results_are_rejected():
    """验证同一个请求只能添加一次结果，新对话开始后也不能追加旧结果。"""
    history = MessageManager("系统")
    history.add_ai_message(tool_request("done"))
    history.add_tool_result("完成", tool_call_id="done")
    with pytest.raises(ValueError):
        history.add_tool_result("重复", tool_call_id="done")
    history.add_user_message("下一轮")
    with pytest.raises(ValueError):
        history.add_tool_result("迟到", tool_call_id="done")
    assert len(history.get_messages()) == 4


@pytest.mark.parametrize("ids", [(None,), ("",), (" ",), ("duplicate", "duplicate"), ("valid", None)])
def test_invalid_tool_request_is_atomic(ids):
    """验证缺失或重复 ID 的 AIMessage 不被部分写入，也不留下待完成状态。"""
    history = MessageManager("系统")
    with pytest.raises(ValueError):
        history.add_ai_message(tool_request(*ids))
    assert len(history.get_messages()) == 1
    history.add_user_message("仍可继续普通对话")


def test_clear_history_preserves_system_and_removes_pending():
    """验证清理删除全部对话及工具关联，保留原系统对象，并且可重复清理。"""
    system = SystemMessage(content="系统", id="system-id")
    history = MessageManager(system)
    history.add_user_message("问题")
    history.add_ai_message(tool_request("old"))
    history.clear_history()
    assert history.get_messages() == [system]
    assert history.get_messages()[0] is system
    with pytest.raises(ValueError):
        history.add_tool_result("过期结果", tool_call_id="old")
    history.add_user_message("新问题")
    history.add_ai_message(AIMessage(content="新回答"))
    history.clear_history()
    history.clear_history()
    assert history.get_messages() == [system]


def test_sessions_and_tool_associations_are_independent():
    """验证不同实例的列表和工具待办独立；一个会话清理或完成请求不影响另一个。"""
    first = MessageManager("系统一")
    second = MessageManager("系统二")
    first.add_user_message("一的问题")
    first.add_ai_message(tool_request("first_only"))
    with pytest.raises(ValueError):
        second.add_tool_result("跨会话结果", tool_call_id="first_only")
    second.add_ai_message(tool_request("second_only"))
    first.clear_history()
    second.add_tool_result("二的结果", tool_call_id="second_only")
    second.add_ai_message(AIMessage(content="二的回答"))
    assert len(first.get_messages()) == 1
    assert len(second.get_messages()) == 4


@pytest.mark.parametrize("content", [None, 1, {}, HumanMessage(content="already a message")])
def test_invalid_user_type(content):
    """验证用户内容的错误类型被拒绝，不改变历史。"""
    history = MessageManager("系统")
    with pytest.raises(TypeError):
        history.add_user_message(content)
    assert len(history.get_messages()) == 1


@pytest.mark.parametrize("content", ["", " \t"])
def test_empty_user_text(content):
    """验证空用户文本被拒绝。"""
    with pytest.raises(ValueError):
        MessageManager("系统").add_user_message(content)


@pytest.mark.parametrize("message", ["content only", None, {"content": "字典"}, HumanMessage(content="用户")])
def test_invalid_ai_type(message):
    """验证模型消息必须为 AIMessage，不能传 content 或其他角色的消息。"""
    history = MessageManager("系统")
    with pytest.raises(TypeError):
        history.add_ai_message(message)
    assert len(history.get_messages()) == 1


def test_invalid_tool_result_type_does_not_consume_request():
    """验证工具结果和 ID 的非法类型不消耗待完成请求，之后仍可补入有效结果。"""
    history = MessageManager("系统")
    history.add_ai_message(tool_request("valid"))
    with pytest.raises(TypeError):
        history.add_tool_result({}, tool_call_id="valid")
    with pytest.raises(TypeError):
        history.add_tool_result("结果", tool_call_id=None)
    assert len(history.get_messages()) == 2
    history.add_tool_result("结果", tool_call_id="valid")


def test_invalid_tool_calls_are_preserved_not_executed():
    """验证解析失败的调用字段完整保留，但不能据此伪造可关联的工具结果。"""
    history = MessageManager("系统")
    response = AIMessage(content="", invalid_tool_calls=[
        {"name": "mock", "args": "{bad-json", "id": "invalid", "error": "mock parse error", "type": "invalid_tool_call"},
    ])
    history.add_ai_message(response)
    assert history.get_messages()[-1] is response
    with pytest.raises(ValueError):
        history.add_tool_result("不可关联", tool_call_id="invalid")
