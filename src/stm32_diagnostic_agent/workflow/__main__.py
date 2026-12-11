"""通过 Python 模块入口运行一次最小工作流并输出 JSON。"""

import argparse
import json
import math
import sqlite3
import sys
from collections.abc import Sequence

from langgraph.errors import GraphRecursionError
from langsmith import tracing_context

from stm32_diagnostic_agent.config import load_execution_settings, load_settings
from stm32_diagnostic_agent.exceptions import BudgetExceeded, ConfigurationError, LLMError, RequestError
from stm32_diagnostic_agent.llm import LLMClient
from stm32_diagnostic_agent.rag.context import SourceReference
from stm32_diagnostic_agent.rag.embeddings import EmbeddingError
from stm32_diagnostic_agent.rag.reranker import RerankError
from stm32_diagnostic_agent.rag.vector_store import VectorStoreError
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.knowledge import open_knowledge_retriever
from stm32_diagnostic_agent.tools.registry import ToolRegistry
from stm32_diagnostic_agent.workflow import (
    AgentWorkflowState,
    DiagnosisWorkflowState,
    build_agent_workflow,
    build_diagnosis_workflow,
    build_workflow,
)
from stm32_diagnostic_agent.workflow.checkpoint import (
    CheckpointError, checkpoint_summary, open_checkpointer, thread_config,
)
from stm32_diagnostic_agent.workflow.diagnosis import source_simulated
from stm32_diagnostic_agent.workflow.modular import build_modular_workflow
from stm32_diagnostic_agent.workflow.parallel import TASK_TYPES, ParallelWorkflowError, build_parallel_workflow

_LOCATION_FIELDS = ("source", "file_type", "chip_model", "page", "section_path", "start_line", "end_line")


def _source_output(source: SourceReference) -> dict:
    """展示可追溯的来源字段及模拟标记，避免输出完整内部 Metadata。"""
    return {
        "reference_id": source.reference_id,
        "chunk_id": source.chunk_id,
        "simulated": source_simulated(source),
        "metadata": {key: source.metadata[key] for key in _LOCATION_FIELDS if key in source.metadata},
    }


def _diagnosis_output(state: DiagnosisWorkflowState) -> dict:
    """只输出诊断、执行状态与来源摘要，省略内部 Prompt 和原始块。"""
    citations = state["sources"]
    references = state["diagnosis_context"]["references"]
    return {
        "query": state["query"], "visited_nodes": state["visited_nodes"],
        "status": state["status"], "result": state["result"], "simulated": True,
        "retrieval_status": state["retrieval_status"], "rerank_status": state["rerank_status"],
        "rerank_error_code": state["rerank_error_code"], "citation_status": citations.status,
        "invalid_citation_count": len(citations.invalid),
        "sources": [_source_output(source) for source in citations.cited] if citations.status == "valid" else [],
        "submitted_sources": [_source_output(source) for source in references.sources.values()],
    }


def _error(code: str) -> int:
    """只展示受控分类，底层异常正文不进入终端或 State。"""
    status = "pending_approval" if code == "pending_approval" else "failed"
    print(json.dumps({"status": status, "error": code}, ensure_ascii=False), file=sys.stderr)
    return 3 if status == "pending_approval" else 1


def _agent_output(state: AgentWorkflowState) -> dict:
    """展示工具名、状态和来源位置，省略参数、回执正文及消息历史。"""
    return {
        **({"query": state["query"]} if state["status"] != "pending_approval" else {}),
        "visited_nodes": state["visited_nodes"],
        "status": state["status"], "exit_reason": state["exit_reason"], "result": state["result"],
        "model_call_count": state["model_call_count"], "tool_call_count": state["tool_call_count"],
        **{key: state[key] for key in (
            "model_node_attempt_count", "model_invoke_attempt_count", "model_request_attempt_count",
            "request_attempt_count", "elapsed_seconds", "error_code", "error_kind", "error_type", "http_status",
            "retry_count", "token_usage", "trace_id", "trace_file", "trace_local_status", "trace_langsmith_status",
            "task_id", "approval_id", "approval_status", "approval_request", "approval_wait_seconds",
            "skills_status", "skills_count",
        ) if state.get(key) is not None},
        "simulated": True,
        "tools": [
            {"round": item.round_number, "name": item.name, "status": item.status, "error_code": item.error_code}
            for item in state["tool_trace"]
        ],
        "sources": [_source_output(source) for source in state["sources"]],
    }


def _print_progress(event: dict) -> None:
    """逐行输出安全进度，将 stdout 留给最终 JSON。"""
    print(json.dumps(event, ensure_ascii=False, allow_nan=False), file=sys.stderr, flush=True)


def _parallel_run(args: argparse.Namespace) -> dict:
    """配置独立并行图，并投影任务状态和来源，不显示原始知识块。"""
    settings = load_execution_settings()
    if args.task_timeout is not None:
        settings = settings.model_copy(update={"task_timeout": args.task_timeout})

    def invoke(messages):
        """只有汇总节点决定生成诊断时才加载聊天模型配置。"""
        return LLMClient(load_settings()).invoke(messages)

    workflow = build_parallel_workflow(
        invoke, create_tool_registry(), settings=settings,
        max_concurrency=3 if args.max_concurrency is None else args.max_concurrency,
        max_tasks=8 if args.max_tasks is None else args.max_tasks,
        max_requests=24 if args.max_requests is None else args.max_requests,
    )
    inputs = {"query": args.query, "checks": args.task}
    if args.device_id is not None:
        inputs["device_id"] = args.device_id
    state = workflow.invoke(inputs, progress=_print_progress if args.stream else None, trace_local=args.trace_local)
    results = state["ordered_results"]
    return {
        **{key: state[key] for key in ("query", "status", "exit_reason", "result", "visited_nodes",
                                      "model_call_count", "request_attempts", "max_requests", "max_concurrency",
                                      "elapsed_seconds", "trace_id", "trace_file", "trace_local_status")},
        "checks": state["checks"], "planned_tasks": [
            {"task_id": task["task_id"], "task_type": task["task_type"]} for task in state["tasks"]
        ],
        "counts": {"planned": len(state["tasks"]), "dispatched": state["dispatched_count"],
                   "executed": sum(item.started for item in results), "successful": sum(item.status == "ok" for item in results),
                   "failed": sum(item.status in ("failed", "timed_out", "budget_exhausted") for item in results),
                   "insufficient": sum(item.status == "insufficient" for item in results)},
        "tasks": [{
            "task_id": item.task_id, "task_type": item.task_type, "status": item.status, "started": item.started,
            "simulated": item.simulated, "error_category": item.error_category, "recoverable": item.recoverable,
            "duration_seconds": item.duration_seconds, "result": item.data,
            "knowledge_chunk_ids": list(dict.fromkeys(chunk.hit.chunk_id for chunk in item.chunks)),
        } for item in results],
        "sources": [_source_output(source) for source in state["sources"]],
        "cited_sources": [_source_output(source) for source in state.get("cited_sources", [])],
    }


def _modular_run(args: argparse.Namespace) -> dict:
    """配置模块化图，只有实际生成结构化分析时才加载模型。"""
    settings = load_execution_settings()
    if args.task_timeout is not None:
        settings = settings.model_copy(update={"task_timeout": args.task_timeout})
    workflow = build_modular_workflow(
        lambda: LLMClient(load_settings()), create_tool_registry(),
        open_retriever=lambda: open_knowledge_retriever(rerank=args.rerank),
        style=args.mode or "hybrid", filters={"source": args.source} if args.source is not None else None,
        method=args.structured_method or "json_mode", settings=settings,
        max_concurrency=3 if args.max_concurrency is None else args.max_concurrency,
        max_tasks=8 if args.max_tasks is None else args.max_tasks,
        max_requests=24 if args.max_requests is None else args.max_requests,
    )
    inputs = {"query": args.query, "diagnosis_mode": args.diagnosis_mode}
    if args.diagnosis_mode == "parallel":
        inputs["checks"] = args.task
        if args.device_id is not None:
            inputs["device_id"] = args.device_id
    return workflow.invoke(inputs, progress=_print_progress if args.stream else None,
                           trace_local=args.trace_local).model_dump(mode="json")


def _agent_run(args: argparse.Namespace) -> dict:
    """在一次保存器生命周期内查询或运行 Agent，内存多轮复用同一张图。"""
    config = {"configurable": {"thread_id": args.thread_id}} if args.thread_id is not None else None
    reading = args.show_state or args.show_history
    with open_checkpointer(args.checkpointer, args.checkpoint_db, create=not (reading or args.resume)) as saver:
        options = {"checkpointer": saver} if saver is not None else {}
        if reading:
            workflow = build_agent_workflow(None, ToolRegistry(), **options)
            if args.show_state:
                return checkpoint_summary(workflow.get_state(config), args.thread_id)
            history = [checkpoint_summary(item, args.thread_id) for item in workflow.get_state_history(config)]
            return {"thread_id": args.thread_id, "returned_count": len(history), "limit": 20, "checkpoints": history}

        settings = load_execution_settings()
        if args.task_timeout is not None:
            settings = settings.model_copy(update={"task_timeout": args.task_timeout})
        if args.require_approval or args.resume:
            options["approval_tools"] = frozenset(args.approval_tools or ["read_voltage"])
        if args.skills:
            options["skills_enabled"] = True
            if args.skills_root is not None:
                options["skills_root"] = args.skills_root
            if args.skills_max_bytes is not None:
                options["skills_max_bytes"] = args.skills_max_bytes
        if args.mcp:
            from stm32_diagnostic_agent.mcp_client import HTTPConfig, StdioConfig

            try:
                options["mcp_config"] = (StdioConfig() if args.mcp == "stdio"
                                         else HTTPConfig(args.mcp_url or "http://127.0.0.1:8000/mcp"))
            except ValueError as error:
                raise ConfigurationError("MCP HTTP 地址配置无效。") from error
        workflow = build_agent_workflow(
            None if args.resume and args.decision == "reject" else LLMClient(load_settings()), create_tool_registry(),
            max_rounds=8 if args.max_rounds is None else args.max_rounds,
            max_tool_calls=16 if args.max_tool_calls is None else args.max_tool_calls,
            execution_settings=settings, max_attempts=args.max_attempts, **options,
        )
        invoke_options = {}
        if args.stream:
            invoke_options["progress"] = _print_progress
        if args.trace_local:
            invoke_options["trace_local"] = True
        if args.trace_langsmith:
            invoke_options["trace_langsmith"] = True

        thread = {"thread_id": args.thread_id} if config is not None else {}
        if args.resume:
            return {**thread, **_agent_output(workflow.resume(
                config, args.approval_id, args.decision, **invoke_options,
            ))}
        turns = []
        for query in (args.query, *args.next_query):
            state = workflow.invoke({"query": query}, **({"config": config} if config else {}), **invoke_options)
            while args.interactive_approval and state["status"] == "pending_approval":
                _print_progress({"thread_id": args.thread_id, **state["approval_request"]})
                print("请输入 approve 或 reject。", file=sys.stderr, flush=True)
                reply = sys.stdin.readline().strip()
                if reply not in ("approve", "reject"):
                    break
                state = workflow.resume(config, state["approval_id"], reply, **invoke_options)
            turn = _agent_output(state)
            turns.append(turn)
            if turn["status"] in ("failed", "budget_exhausted", "timed_out", "pending_approval", "rejected"):
                break
        if args.next_query:
            return {**thread, "status": turns[-1]["status"], "turns": turns}
        return {**thread, **turns[0]}


def main(argv: Sequence[str] | None = None) -> int:
    """按互斥模式运行图，普通调用沿用原模拟输出。"""
    parser = argparse.ArgumentParser(description="运行 STM32 LangGraph 工作流")
    parser.add_argument("query", nargs="?", help="需要记录的 STM32 症状")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--real", action="store_true", help="使用已配置的知识库和诊断模型")
    modes.add_argument("--agent", action="store_true", help="运行带工具调用的 Agent 工作流")
    modes.add_argument("--parallel", action="store_true", help="运行 Send 并行诊断工作流")
    modes.add_argument("--modular", action="store_true", help="运行模块化诊断并输出结构化报告")
    parser.add_argument("--diagnosis-mode", choices=("knowledge", "parallel"))
    parser.add_argument("--structured-method", choices=("json_mode", "function_calling", "prompt_json"))
    parser.add_argument("--task", action="append", choices=TASK_TYPES, default=[], help="显式增加一项并行检查")
    parser.add_argument("--device-id", help="并行设备检查的模拟设备编号")
    parser.add_argument("--max-concurrency", type=int, help="并行 Worker 上限，默认 3")
    parser.add_argument("--max-tasks", type=int, help="并行工作流的任务总数上限，默认 8")
    parser.add_argument("--max-requests", type=int, help="并行工作流的 HTTP 尝试总额度，默认 24")
    parser.add_argument("--max-rounds", type=int, help="Agent 模型调用上限，默认 8")
    parser.add_argument("--max-tool-calls", type=int, help="Agent 工具请求上限，默认 16")
    parser.add_argument("--max-attempts", type=int, help="Agent 模型节点每轮总尝试上限，包含首次")
    parser.add_argument("--task-timeout", type=float, help="Agent 整体时间预算，单位秒")
    parser.add_argument("--mode", choices=("hybrid", "vector", "keyword"))
    parser.add_argument("--rerank", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--source", help="知识库来源的精确匹配条件")
    parser.add_argument("--stream", action="store_true", help="逐行输出安全进度至 stderr")
    parser.add_argument("--trace-local", action="store_true", help="写入 logs/traces 下的安全 JSONL")
    parser.add_argument("--trace-langsmith", action="store_true", help="显式向 LangSmith 发送安全追踪")
    parser.add_argument("--checkpointer", choices=("none", "memory", "sqlite"), default="none")
    parser.add_argument("--thread-id", help="明确指定会话 ID")
    parser.add_argument("--checkpoint-db", help="本地 .sqlite3 文件，默认 data/checkpoints/agent.sqlite3")
    queries = parser.add_mutually_exclusive_group()
    queries.add_argument("--show-state", action="store_true", help="查看最新 SQLite 检查点摘要")
    queries.add_argument("--show-history", action="store_true", help="查看最近 20 条 SQLite 检查点")
    parser.add_argument("--next-query", action="append", default=[], help="同一内存会话的下一问，可重复")
    parser.add_argument("--require-approval", action="store_true", help="启用工具批次人工审批")
    parser.add_argument("--approval-tools", action="append", help="需要审批的工具，默认 read_voltage，可重复")
    parser.add_argument("--resume", action="store_true", help="从 SQLite 恢复当前待审批批次")
    parser.add_argument("--decision", choices=("approve", "reject"))
    parser.add_argument("--approval-id", help="当前待处理审批请求的 ID")
    parser.add_argument("--interactive-approval", action="store_true", help="在内存模式的同一进程内输入审批决定")
    parser.add_argument("--mcp", choices=("stdio", "streamable-http"), help="为 Agent 启用本机 MCP 工具")
    parser.add_argument("--mcp-url", help="本机 Streamable HTTP 的 MCP 端点")
    parser.add_argument("--skills", action="store_true", help="为 LangGraph Agent 启用本地技能")
    parser.add_argument("--skills-root", help="可信本地技能目录，默认 .agents/skills")
    parser.add_argument("--skills-max-bytes", type=int, help="单任务累计技能载荷上限，默认 131072 字节")
    args = parser.parse_args(argv)
    if args.modular != (args.diagnosis_mode is not None):
        parser.error("--modular 与 --diagnosis-mode 必须一起使用。")
    if not args.modular and args.structured_method is not None:
        parser.error("--structured-method 须与 --modular 一起使用。")
    parallel_mode = args.parallel or (args.modular and args.diagnosis_mode == "parallel")
    knowledge_mode = args.real or (args.modular and args.diagnosis_mode == "knowledge")
    if not parallel_mode and (args.task or any(value is not None for value in (
        args.device_id, args.max_concurrency, args.max_tasks,
    ))):
        parser.error("并行检查及并行额度须用于并行诊断。")
    if not (parallel_mode or args.modular) and args.max_requests is not None:
        parser.error("--max-requests 须用于并行或模块化诊断。")
    if parallel_mode and args.device_id is not None and all(task == "knowledge" for task in args.task):
        parser.error("--device-id 须配合并行设备检查。")
    reading = args.show_state or args.show_history
    if args.skills and (not args.agent or reading):
        parser.error("--skills 只用于执行或恢复 --agent 任务。")
    if args.skills_root is not None and not args.skills:
        parser.error("--skills-root 需要 --skills。")
    if args.skills_max_bytes is not None and (not args.skills or args.skills_max_bytes <= 0):
        parser.error("--skills-max-bytes 需要 --skills 和正整数字节数。")
    if args.mcp and (not args.agent or reading):
        parser.error("--mcp 只用于执行或恢复 --agent 任务。")
    if args.mcp_url is not None and args.mcp != "streamable-http":
        parser.error("--mcp-url 需要 --mcp streamable-http。")
    if not (reading or args.resume) and (args.query is None or not args.query.strip()):
        parser.error("请输入非空的问题文本。")
    approval_options = (args.require_approval or args.approval_tools or args.resume or args.decision
                        or args.approval_id or args.interactive_approval)
    if approval_options and (not args.agent or reading or args.checkpointer == "none"):
        parser.error("人工审批须配合 --agent 和保存器，且不能与状态查询一起使用。")
    if args.resume and (args.query is not None or args.checkpointer != "sqlite" or not args.decision
                        or not args.approval_id or args.next_query or args.interactive_approval):
        parser.error("--resume 需要 SQLite、--approval-id 和 --decision，请省略原问题。")
    if not args.resume and (args.decision or args.approval_id):
        parser.error("--decision 和 --approval-id 须与 --resume 一起使用。")
    if args.approval_tools and not (args.require_approval or args.resume):
        parser.error("--approval-tools 需要开启审批或恢复待审批任务。")
    if args.interactive_approval and (not args.require_approval or args.checkpointer != "memory"):
        parser.error("--interactive-approval 仅用于启用审批的内存会话。")
    if not args.agent and (args.checkpointer != "none" or args.thread_id is not None
                           or args.checkpoint_db is not None or reading or args.next_query):
        parser.error("检查点选项须与 --agent 一起使用。")
    if args.checkpointer != "none":
        try:
            thread_config({"configurable": {"thread_id": args.thread_id}})
        except CheckpointError:
            parser.error("请提供合法的 --thread-id，使用 1 至 64 个 ASCII 字母、数字、下划线或连字符，首字符为字母或数字。")
    elif args.thread_id is not None:
        parser.error("--thread-id 需要显式启用保存器。")
    if args.checkpoint_db is not None and args.checkpointer != "sqlite":
        parser.error("--checkpoint-db 仅支持 SQLite。")
    if reading and (args.checkpointer != "sqlite" or args.query is not None or args.next_query
                    or args.stream or args.trace_local or args.trace_langsmith):
        parser.error("状态查询仅支持 SQLite，请省略问题及流式和追踪选项。")
    if args.next_query and (args.checkpointer != "memory" or any(not query.strip() for query in args.next_query)):
        parser.error("--next-query 仅用于内存保存器，问题须为非空文本。")
    if args.source is not None and not args.source.strip():
        parser.error("--source 不能为空。")
    if not knowledge_mode and any(value is not None for value in (args.mode, args.rerank, args.source)):
        parser.error("检索选项须用于知识诊断。")
    if not args.agent and any(value is not None for value in (
        args.max_rounds, args.max_tool_calls, args.max_attempts,
    )):
        parser.error("执行额度须与 --agent 一起使用。")
    if not (args.agent or args.parallel or args.modular) and (args.task_timeout is not None or args.stream or args.trace_local):
        parser.error("时间预算和本地追踪须用于 Agent、并行或模块化诊断。")
    if not args.agent and args.trace_langsmith:
        parser.error("云端追踪须与 --agent 一起使用。")
    if args.max_rounds is not None and args.max_rounds < 1:
        parser.error("--max-rounds 必须为正整数。")
    if args.max_tool_calls is not None and args.max_tool_calls < 0:
        parser.error("--max-tool-calls 必须为非负整数。")
    if args.max_attempts is not None and not 1 <= args.max_attempts <= 11:
        parser.error("--max-attempts 必须为 1 至 11 的整数。")
    if args.task_timeout is not None and (not math.isfinite(args.task_timeout) or args.task_timeout <= 0):
        parser.error("--task-timeout 必须是有限正数。")

    if args.modular:
        try:
            output = _modular_run(args)
        except ParallelWorkflowError as error:
            return _error(error.code)
        except ConfigurationError:
            return _error("configuration")
    elif args.parallel:
        try:
            output = _parallel_run(args)
        except ParallelWorkflowError as error:
            return _error(error.code)
        except ConfigurationError:
            return _error("configuration")
    elif args.agent:
        try:
            output = _agent_run(args)
        except CheckpointError as error:
            return _error(error.code)
        except sqlite3.Error:
            return _error("checkpoint_storage")
        except ConfigurationError:
            return _error("configuration")
        except LLMError as error:
            return _error(f"llm:{error.code}")
        except RequestError as error:
            return _error(error.code)
        except BudgetExceeded as error:
            print(json.dumps({"status": "timed_out", "exit_reason": error.code}, ensure_ascii=False))
            return 1
        except GraphRecursionError:
            return _error("graph_recursion_limit")
    elif args.real:
        try:
            llm = LLMClient(load_settings())
            with tracing_context(enabled=False, parent=False), open_knowledge_retriever(rerank=args.rerank) as retriever:
                graph = build_diagnosis_workflow(
                    llm, retriever, mode=args.mode or "hybrid",
                    metadata_filter={"source": args.source} if args.source is not None else None,
                )
                output = _diagnosis_output(graph.invoke({"query": args.query}))
        except ConfigurationError:
            return _error("configuration")
        except LLMError as error:
            return _error(f"llm:{error.code}")
        except (EmbeddingError, RerankError, VectorStoreError) as error:
            return _error(f"retrieval:{error.code}")
    else:
        with tracing_context(enabled=False, parent=False):
            state = build_workflow().invoke({"query": args.query})
        output = {
            **state,
            "messages": [{"type": message.type, "content": message.content} for message in state["messages"]],
        }
    try:
        encoded = json.dumps(output, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError, OverflowError, RecursionError):
        return _error("output_serialization")
    print(encoded)
    if reading:
        return 0
    if output.get("status") == "pending_approval":
        return 3
    if output.get("status") == "rejected":
        return 4
    return int(output.get("status") in ("failed", "budget_exhausted", "timed_out"))


if __name__ == "__main__":
    raise SystemExit(main())
