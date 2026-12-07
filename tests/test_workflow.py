"""离线验证最小 LangGraph 流程、状态更新与命令行入口。"""

import json
from copy import deepcopy

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph import END, START
from langgraph.graph.message import add_messages

from stm32_diagnostic_agent.workflow import WorkflowState, build_workflow
from stm32_diagnostic_agent.workflow.__main__ import main
from stm32_diagnostic_agent.workflow.nodes import finalize, prepare_diagnosis, validate_input

_ORDER = ["validate_input", "prepare_diagnosis", "finalize"]
_QUERY = "STM32串口接收偶尔丢包"


def test_compile_creates_only_fixed_edges():
    """检查编译后的图只包含约定的固定边。"""
    compiled = build_workflow()
    assert {(edge.source, edge.target) for edge in compiled.get_graph().edges} == {
        (START, "validate_input"),
        ("validate_input", "prepare_diagnosis"),
        ("prepare_diagnosis", "finalize"),
        ("finalize", END),
    }


def test_state_flows_through_all_nodes():
    """从最小输入运行三个节点，核对归一化、上下文标记和最终结果。"""
    result = build_workflow().invoke({"query": f"  {_QUERY}  "})
    assert {key: value for key, value in result.items() if key != "messages"} == {
        "query": _QUERY,
        "diagnosis_context": {"simulated": True, "symptom": _QUERY},
        "result": f"模拟演示：已记录症状「{_QUERY}」，等待进一步排查。",
        "visited_nodes": _ORDER,
    }
    human, ai = result["messages"]
    assert isinstance(human, HumanMessage) and human.content == _QUERY
    assert isinstance(ai, AIMessage) and ai.content == result["result"]
    assert human.id and ai.id and human.id != ai.id
    assert ai.tool_calls == [] and ai.invalid_tool_calls == []


def test_visited_nodes_appends_each_local_update_once():
    """预置一条记录，验证图的列表 Reducer 按顺序追加并保留输入。"""
    visited = ["已有记录"]
    result = build_workflow().invoke({"query": _QUERY, "visited_nodes": visited})
    assert result["visited_nodes"] == ["已有记录", *_ORDER]
    assert visited == ["已有记录"]


def test_regular_fields_are_overwritten():
    """在同一次调用中写入新问题、上下文及结果时，普通字段使用覆盖语义。"""
    original_context = {"simulated": True, "symptom": "旧症状"}
    state = {"query": f" {_QUERY} ", "diagnosis_context": original_context, "result": "旧结果"}
    result = build_workflow().invoke(state)
    assert result["query"] == _QUERY
    assert result["diagnosis_context"] == {"simulated": True, "symptom": _QUERY}
    assert result["result"] == f"模拟演示：已记录症状「{_QUERY}」，等待进一步排查。"
    assert state == {"query": f" {_QUERY} ", "diagnosis_context": original_context, "result": "旧结果"}
    assert original_context == {"simulated": True, "symptom": "旧症状"}


def test_add_messages_appends_new_id_without_changing_input_lists():
    """不同 ID 顺序追加，保留消息类型和原列表内容。"""
    left = [HumanMessage(content="问题", id="question")]
    right = [AIMessage(content="回答", id="answer")]
    before = deepcopy((left, right))
    result = add_messages(left, right)
    assert [(message.id, type(message)) for message in result] == [
        ("question", HumanMessage), ("answer", AIMessage),
    ]
    assert result is not left and result is not right and (left, right) == before


def test_add_messages_replaces_same_id_at_original_position():
    """相同 ID 更新已有内容，保留旧位置及其他消息顺序。"""
    left = [HumanMessage(content="旧问题", id="question"), AIMessage(content="回答", id="answer")]
    right = [HumanMessage(content="修正问题", id="question"), HumanMessage(content="追问", id="next")]
    before = deepcopy((left, right))
    result = add_messages(left, right)
    assert [(message.id, message.content, type(message)) for message in result] == [
        ("question", "修正问题", HumanMessage), ("answer", "回答", AIMessage),
        ("next", "追问", HumanMessage),
    ]
    assert (left, right) == before


@pytest.mark.parametrize("query", ["", " \t\n ", 1])
def test_invalid_query_is_rejected(query):
    """空白或运行时传入的非文本均用 ValueError 明确拒绝。"""
    with pytest.raises(ValueError, match="非空"):
        build_workflow().invoke({"query": query})


def test_reused_graph_has_independent_state():
    """复用同一个编译图，前一次输出的可变字段不会污染下一次。"""
    graph = build_workflow()
    first = graph.invoke({"query": _QUERY})
    first["visited_nodes"].append("调用者修改")
    first["diagnosis_context"]["symptom"] = "调用者修改"
    first["messages"][0].content = "调用者修改"
    first["messages"].append(HumanMessage(content="调用者追加"))
    second = graph.invoke({"query": "模拟复位问题"})
    assert second["visited_nodes"] == _ORDER
    assert second["diagnosis_context"] == {"simulated": True, "symptom": "模拟复位问题"}
    assert second["result"] == "模拟演示：已记录症状「模拟复位问题」，等待进一步排查。"
    assert [message.content for message in second["messages"]] == ["模拟复位问题", second["result"]]


@pytest.mark.parametrize("node", [validate_input, prepare_diagnosis, finalize])
def test_node_does_not_mutate_input_or_share_trace(node):
    """从有嵌套可变字段的状态执行单节点，核对调用前后的输入完全一致。"""
    state: WorkflowState = {
        "query": _QUERY,
        "diagnosis_context": {"simulated": True, "symptom": _QUERY},
        "visited_nodes": ["已有记录"],
        "messages": [HumanMessage(content="已有对话", id="prior")],
    }
    before = deepcopy(state)
    update = node(state)
    assert state == before
    assert update["visited_nodes"] is not state["visited_nodes"]
    assert update["visited_nodes"] == [node.__name__]
    if node is prepare_diagnosis:
        assert "messages" not in update
    else:
        assert update["messages"] is not state["messages"]
    if "diagnosis_context" in update:
        assert update["diagnosis_context"] is not state["diagnosis_context"]


def test_cli_displays_json(capsys):
    """正常入口输出完整 JSON，保留中文输入及执行顺序。"""
    assert main([_QUERY]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["query"] == _QUERY and state["visited_nodes"] == _ORDER
    assert state["diagnosis_context"]["simulated"] is True and state["result"].startswith("模拟演示")
    assert state["messages"] == [
        {"type": "human", "content": _QUERY},
        {"type": "ai", "content": state["result"]},
    ]


def test_cli_rejects_blank_without_results(capsys):
    """非法输入只显示错误并以参数错误退出，不生成诊断结果。"""
    with pytest.raises(SystemExit) as error:
        main(["  "])
    captured = capsys.readouterr()
    assert error.value.code == 2 and captured.out == "" and "非空" in captured.err
