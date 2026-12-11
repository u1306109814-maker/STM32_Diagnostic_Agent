"""用 Mock LLM 验证 Skills 与现有 LangGraph Agent、审批和只读工具协作。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langgraph.checkpoint.memory import InMemorySaver

from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.config import ExecutionSettings
from stm32_diagnostic_agent.skills import SkillLoader
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import build_agent_workflow
from stm32_diagnostic_agent.workflow import __main__ as cli
from stm32_diagnostic_agent.workflow.checkpoint import open_checkpointer
from stm32_diagnostic_agent.workflow.skills import SkillsRun, commit_skill_reply
from tests.test_mcp_agent import stdio_config
from tests.test_mcp_client import stdio_processes

UART = "stm32-uart-diagnosis"
CHECKLIST = "references/uart-checklist.md"
THREAD = {"configurable": {"thread_id": "skills-approval"}}


def _model(*responses):
    """按顺序返回工具请求和最终文本。"""
    llm = Mock()
    llm.invoke.side_effect = responses
    return llm


def _call(tool_name, call_id, **args):
    """构造具有确定调用 ID 的模型请求。"""
    return {"name": tool_name, "id": call_id, "args": args}


def _batch(*calls):
    """构造一轮工具调用批次。"""
    return AIMessage(content="", tool_calls=list(calls))


def _activation(call_id="activate", name=UART):
    """构造技能激活请求。"""
    return _call("activate_skill", call_id, name=name)


def _resource(call_id="reference", name=UART, path=CHECKLIST):
    """构造参考资料读取请求。"""
    return _call("read_skill_resource", call_id, name=name, relative_path=path)


def _replies(state):
    """通过模型原始调用 ID 索引工具回执。"""
    return {m.tool_call_id: json.loads(m.content) for m in state["messages"] if isinstance(m, ToolMessage)}


@pytest.fixture
def skill_root(tmp_path):
    """提供可在审批等待期间修改的独立技能目录。"""
    skill = tmp_path / UART
    (skill / "references").mkdir(parents=True)
    (skill / "SKILL.md").write_text(f"---\nname: {UART}\ndescription: UART catalog\n---\nUART-INSTRUCTIONS\n",
                                    encoding="utf-8")
    (skill / CHECKLIST).write_text("UART-REFERENCE", encoding="utf-8")
    return tmp_path


@pytest.mark.parametrize(("option", "status"), [("disabled", None), ("missing", "unavailable"), ("empty", "empty")])
def test_disabled_or_unavailable_skills_preserve_regular_turn(tmp_path, option, status):
    """默认关闭、根目录缺失及空目录均保留普通问答。"""
    llm = _model(AIMessage(content="ordinary answer"))
    root = tmp_path / "missing" if option == "missing" else tmp_path
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=option != "disabled", skills_root=root
                                  ).invoke({"query": "ordinary question"})
    assert result["status"] == "completed" and result.get("skills_status") == status
    assert llm.invoke.call_args.kwargs["tools"] == []
    assert [message.type for message in llm.invoke.call_args.args[0]] == ["system", "human"]


def test_project_catalog_activation_and_resource_are_progressive(monkeypatch):
    """验证真实项目目录、隐藏 Runtime 参数及按需把 UART 资料放入回执。"""
    opens = []
    original = Path.open

    def observe(self, *args, **kwargs):
        """记录技能目录内实际打开的文件。"""
        if ".agents" in self.parts:
            opens.append(self.name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe)
    llm = _model(_batch(_activation()), _batch(_resource()), AIMessage(content="UART analysis"))
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True).invoke({"query": "UART receive loss"})
    assert result["status"] == "completed" and result["tool_call_count"] == 2
    first, second, third = llm.invoke.call_args_list
    assert isinstance(first.args[0][0], SystemMessage) and "外部资料" in first.args[0][0].text
    catalog = json.loads(first.args[0][1].text)["available_skills"]
    assert isinstance(first.args[0][1], HumanMessage)
    assert [entry["name"] for entry in catalog] == ["stm32-dma-diagnosis", "stm32-power-diagnosis", UART]
    assert all(set(entry) == {"name", "description"} for entry in catalog)
    assert all("runtime" not in convert_to_openai_tool(tool)["function"]["parameters"]["properties"]
               for tool in first.kwargs["tools"])
    assert not any(isinstance(message, ToolMessage) for message in first.args[0])
    assert [message.name for message in second.args[0] if isinstance(message, ToolMessage)] == ["activate_skill"]
    assert opens == ["SKILL.md"] * 6 + ["uart-checklist.md"]
    assert [message.tool_call_id for message in third.args[0] if isinstance(message, ToolMessage)] == ["activate", "reference"]
    replies = _replies(result)
    assert "# STM32 UART 接收诊断" in replies["activate"]["body"]
    assert replies["reference"]["text"].startswith("# STM32 UART 接收故障排查清单")
    assert all("available_skills" not in message.text for message in result["messages"])
    assert len(result["skill_loads"]) == 2 and all("body" not in item for item in result["skill_loads"])


def test_optional_use_and_trace_excludes_skill_content(skill_root, tmp_path):
    """可直接回答非相关问题，可观测事件只包含安全投影。"""
    llm = _model(AIMessage(content="no skill needed"), _batch(_activation()), AIMessage(content="supported"))
    graph = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, skills_root=skill_root)
    assert graph.invoke({"query": "FreeRTOS notification"})["tool_call_count"] == 0
    result = graph.invoke({"query": "UART"}, trace_local=True, trace_directory=tmp_path / "trace")
    trace = Path(result["trace_file"]).read_text(encoding="utf-8")
    assert "skills_discovery" in trace and "skill_load" in trace and "activate_skill" in trace
    assert "UART-INSTRUCTIONS" not in trace and "UART catalog" not in trace


def test_duplicate_payloads_and_same_batch_dependency(skill_root):
    """同批次的新激活不授予资源读取权，后续重复回执只有摘要。"""
    llm = _model(_batch(_activation(), _resource("early")),
                 _batch(_activation("duplicate-skill"), _resource(), _resource("duplicate-resource")),
                 AIMessage(content="completed"))
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, skills_root=skill_root
                                  ).invoke({"query": "UART"})
    replies = _replies(result)
    assert replies["early"]["code"] == "skill_not_activated"
    assert replies["duplicate-skill"]["status"] == replies["duplicate-resource"]["status"] == "already_loaded"
    assert replies["duplicate-resource"]["original_call_id"] == "reference"
    assert result["status"] == "completed" and result["tool_call_count"] == 5
    assert len(result["skill_loads"]) == 2


def test_payload_reissued_if_original_receipt_no_longer_in_context(skill_root):
    """有加载记录但原回执不可用时，重新提交完整内容。"""
    llm = _model(_batch(_activation()), AIMessage(content="done"))
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, skills_root=skill_root
                                  ).invoke({"query": "UART"})
    records = list(result["skill_loads"])
    original = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    new_reply = original.model_copy(update={"tool_call_id": "second", "artifact": {**records[0], "call_id": "second"}})
    visible = {"messages": [HumanMessage(content="UART")], "skill_loads": records}
    reply, duplicate = commit_skill_reply(new_reply, visible, records, [], SkillsRun.discover(skill_root))
    assert not duplicate and reply.content == original.content
    assert records[-1]["call_id"] == "second"


def test_unknown_failure_and_budget_stay_in_existing_loop(skill_root):
    """技能错误可恢复，技能工具遵守已有整批次数预算。"""
    llm = _model(_batch(_activation("unknown", name="invented"), _resource("denied")), AIMessage(content="missing"))
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, skills_root=skill_root
                                  ).invoke({"query": "UART"})
    assert _replies(result)["unknown"]["code"] == "skill_unknown"
    assert _replies(result)["denied"]["code"] == "skill_not_activated"

    def delete_before_call(*args, **kwargs):
        """在目录披露后删除技能文件，验证失败通过安全回执返回。"""
        (skill_root / UART / "SKILL.md").unlink()
        llm.invoke.side_effect = [AIMessage(content="missing")]
        return _batch(_activation())

    llm.invoke.side_effect = delete_before_call
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, skills_root=skill_root
                                  ).invoke({"query": "UART"})
    assert _replies(result)["activate"]["code"] == "skill_load_failed"

    llm = _model(_batch(_activation()))
    result = build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, max_tool_calls=0
                                  ).invoke({"query": "UART"})
    assert result["status"] == "budget_exhausted" and result["tool_call_count"] == 0
    assert result["skill_loads"] == []


def test_new_task_same_thread_drops_authorization_and_hides_body(skill_root):
    """同一线程的新问题不能继续用上一次授权或正文。"""
    llm = _model(_batch(_activation()), AIMessage(content="done"),
                 _batch(_resource()), AIMessage(content="no authorization"))
    graph = build_agent_workflow(llm, ToolRegistry(), checkpointer=InMemorySaver(),
                                 skills_enabled=True, skills_root=skill_root)
    graph.invoke({"query": "UART"}, THREAD)
    second = graph.invoke({"query": "new task"}, THREAD)
    assert second["skill_loads"] == [] and _replies(second)["reference"]["code"] == "skill_not_activated"
    projected = llm.invoke.call_args_list[2].args[0]
    assert not any("UART-INSTRUCTIONS" in m.text for m in projected)


@pytest.mark.parametrize("changed", [False, True])
def test_sqlite_resume_restores_only_verified_authorization(skill_root, tmp_path, changed):
    """重建图及运行时后复核持久化技能身份、工具审批及累计预算。"""
    llm = _model(_batch(_activation()), _batch(_resource()), AIMessage(content="done"))
    db = tmp_path / "skills.sqlite3"

    def build(saver):
        """以同一策略编译两个独立执行片段。"""
        return build_agent_workflow(llm, ToolRegistry(), skills_enabled=True, skills_root=skill_root,
                                    checkpointer=saver, approval_tools=frozenset({"read_skill_resource"}),
                                    max_tool_calls=2)

    with open_checkpointer("sqlite", db) as saver:
        paused = build(saver).invoke({"query": "UART"}, THREAD)
        assert paused["status"] == "pending_approval" and paused["tool_call_count"] == 1
        assert paused["approval_request"]["tools"][0]["name"] == "read_skill_resource"
        assert paused["skill_loads"][0]["call_id"] == "activate"
    if changed:
        path = skill_root / UART / "SKILL.md"
        path.write_text(path.read_text(encoding="utf-8").replace("UART-INSTRUCTIONS", "REPLACED"), encoding="utf-8")
    with open_checkpointer("sqlite", db, create=False) as saver:
        resumed = build(saver).resume(THREAD, paused["approval_id"], "approve")
    assert resumed["tool_call_count"] == 2 and resumed["model_call_count"] == 3
    result = _replies(resumed)["reference"]
    if changed:
        assert result["code"] == "skill_changed"
        assert not any("UART-INSTRUCTIONS" in m.text for m in llm.invoke.call_args.args[0])
    else:
        assert result["text"] == "UART-REFERENCE"


def test_local_mcp_and_rag_tools_share_skills_agent(stdio_config, stdio_processes):
    """使用真实本机 MCP、已有本地工具及离线检索替身验证组合链路。"""
    row = RankedChunk(RetrievalResult("uart-1", "Simulated UART note", 0.1, {"source": "uart.md"}), 1)
    retrieve = Mock(return_value=ControlledResults([row], [row], [row], 19, "disabled"))
    registry = create_tool_registry()
    registry.remove("search_knowledge")
    registry.register(create_knowledge_tool(retrieve))
    llm = _model(_batch(_activation()), _batch(
        _call("search_knowledge", "kb", query="UART"),
        _call("read_voltage", "local", device_id="SIM-002"),
        _call("mcp_device__read_voltage", "mcp", device_id="SIM-002"),
    ), AIMessage(content="simulated voltage"))
    result = build_agent_workflow(llm, registry, mcp_config=stdio_config, skills_enabled=True
                                  ).invoke({"query": "diagnose UART"})
    assert result["tool_call_count"] == 4 and result["status"] == "completed"
    replies = _replies(result)
    retrieve.assert_called_once_with("UART", "hybrid", {})
    assert replies["mcp"]["voltage_v"] == replies["local"]["voltage_v"] == 2.8
    assert replies["mcp"]["simulated"] is True and replies["mcp"]["mcp_source"]["tool"] == "read_voltage"
    assert stdio_processes and stdio_processes[0].returncode is not None
    assert not registry.contains("activate_skill")


def test_cli_skills_flags_and_safe_output(skill_root, monkeypatch, capsys):
    """真实 CLI 路由通过模型替身验证，可观测输出不带正文或内部路径。"""
    llm = _model(_batch(_activation()), AIMessage(content="UART conclusion"))
    monkeypatch.setattr(cli, "load_settings", Mock(return_value=object()))
    monkeypatch.setattr(cli, "load_execution_settings", ExecutionSettings)
    monkeypatch.setattr(cli, "LLMClient", Mock(return_value=llm))
    assert cli.main(["--agent", "--skills", "--skills-root", str(skill_root), "UART"]) == 0
    text = capsys.readouterr().out
    output = json.loads(text)
    assert output["skills_count"] == 1 and output["skills_status"] == "enabled"
    assert output["tools"][0]["name"] == "activate_skill" and output["tools"][0]["status"] == "ok"
    assert "UART-INSTRUCTIONS" not in text and str(skill_root) not in text
    with pytest.raises(SystemExit, match="2"):
        cli.main(["--skills", "UART"])
