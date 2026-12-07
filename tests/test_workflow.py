"""离线验证最小 LangGraph 流程、状态更新与命令行入口。"""

import json
from copy import deepcopy

import pytest
from langgraph.graph import END, START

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
    assert result == {
        "query": _QUERY,
        "diagnosis_context": {"simulated": True, "symptom": _QUERY},
        "result": f"模拟演示：已记录症状「{_QUERY}」，等待进一步排查。",
        "visited_nodes": _ORDER,
    }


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
    second = graph.invoke({"query": "模拟复位问题"})
    assert second["visited_nodes"] == _ORDER
    assert second["diagnosis_context"] == {"simulated": True, "symptom": "模拟复位问题"}
    assert second["result"] == "模拟演示：已记录症状「模拟复位问题」，等待进一步排查。"


@pytest.mark.parametrize("node", [validate_input, prepare_diagnosis, finalize])
def test_node_does_not_mutate_input_or_share_trace(node):
    """从有嵌套可变字段的状态执行单节点，核对调用前后的输入完全一致。"""
    state: WorkflowState = {
        "query": _QUERY,
        "diagnosis_context": {"simulated": True, "symptom": _QUERY},
        "visited_nodes": ["已有记录"],
    }
    before = deepcopy(state)
    update = node(state)
    assert state == before
    assert update["visited_nodes"] is not state["visited_nodes"]
    if "diagnosis_context" in update:
        assert update["diagnosis_context"] is not state["diagnosis_context"]


def test_cli_displays_json(capsys):
    """正常入口输出完整 JSON，保留中文输入及执行顺序。"""
    assert main([_QUERY]) == 0
    state = json.loads(capsys.readouterr().out)
    assert state["query"] == _QUERY and state["visited_nodes"] == _ORDER
    assert state["diagnosis_context"]["simulated"] is True and state["result"].startswith("模拟演示")


def test_cli_rejects_blank_without_results(capsys):
    """非法输入只显示错误并以参数错误退出，不生成诊断结果。"""
    with pytest.raises(SystemExit) as error:
        main(["  "])
    captured = capsys.readouterr()
    assert error.value.code == 2 and captured.out == "" and "非空" in captured.err
