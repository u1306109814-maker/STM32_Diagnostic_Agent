"""将已授权的 MCP 工具和结果接入现有同步 Tool Registry。"""

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import re
from typing import Any

from jsonschema import Draft202012Validator
from jsonschema.exceptions import SchemaError, ValidationError
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from mcp.types import CallToolResult, TextContent, Tool
from pydantic import ValidationError as InputValidationError

from stm32_diagnostic_agent.exceptions import ConfigurationError, ErrorKind, RequestError
from stm32_diagnostic_agent.execution import current_execution
from stm32_diagnostic_agent.mcp_client.client import ConnectionError, ProtocolError, RequestTimeout
from stm32_diagnostic_agent.mcp_client.freshness import reading_freshness
from stm32_diagnostic_agent.tools.devices import DeviceIdInput
from stm32_diagnostic_agent.tools.registry import ToolRegistry


# 授权及模型可见描述由项目提供，服务端返回的自由文本说明不参与授权或提示。
_ALLOWED_TOOLS = {
    "get_device_status": "通过 MCP 查询模拟设备的运行状态。参数 device_id 为模拟设备编号。",
    "read_voltage": "通过 MCP 读取模拟设备的供电电压（V）。参数 device_id 为模拟设备编号。",
    "read_temperature": "通过 MCP 读取模拟设备的温度（°C）。参数 device_id 为模拟设备编号。",
    "get_fault_code": "通过 MCP 读取模拟设备的故障码。参数 device_id 为模拟设备编号。",
}
_READING_FIELDS = {
    "get_device_status": "status", "read_voltage": "voltage_v",
    "read_temperature": "temperature_c", "get_fault_code": "fault_code",
}
_RESULT_LIMIT_BYTES = 16 * 1024
_SCHEMA_MAPS = {"properties", "patternProperties", "dependentSchemas"}
_SCHEMA_CHILDREN = {
    "additionalProperties", "unevaluatedProperties", "propertyNames", "items", "contains",
    "unevaluatedItems", "not", "if", "then", "else",
}
_SCHEMA_LISTS = {"allOf", "anyOf", "oneOf", "prefixItems"}
_ANNOTATIONS = {"title", "description", "examples", "default", "$comment", "readOnly", "writeOnly", "deprecated"}
_CONSTRAINTS = {
    "type", "required", "dependentRequired", "enum", "const", "format", "pattern",
    "minLength", "maxLength", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum", "multipleOf",
    "minProperties", "maxProperties", "minItems", "maxItems", "uniqueItems", "minContains", "maxContains",
}


def _schema_constraints(schema: dict | bool) -> dict | bool:
    """复制验证关键字，去除不可信说明；拒绝未知关键字和引用。"""
    if isinstance(schema, bool):
        return schema
    clean = {}
    for key, value in schema.items():
        if key in _SCHEMA_MAPS:
            clean[key] = {name: _schema_constraints(child) for name, child in value.items()}
        elif key in _SCHEMA_CHILDREN:
            clean[key] = _schema_constraints(value)
        elif key in _SCHEMA_LISTS:
            clean[key] = [_schema_constraints(child) for child in value]
        elif key in _CONSTRAINTS:
            clean[key] = deepcopy(value)
        elif key not in _ANNOTATIONS and (key != "$schema" or value != Draft202012Validator.META_SCHEMA["$id"]):
            raise ConfigurationError("MCP 工具 Schema 使用了不受支持的关键字、引用或方言。")
    return clean


def _checked_schema(schema: dict) -> dict:
    """校验服务端 Schema 并返回无说明文本的验证约束。"""
    try:
        Draft202012Validator.check_schema(schema)
    except SchemaError:
        raise ConfigurationError("MCP 工具 Schema 无效。") from None
    return _schema_constraints(schema)


def _bound_result(data: dict) -> None:
    """拒绝超出模型输入限额的结果或无法安全序列化的结构。"""
    try:
        size = len(json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))
    except (TypeError, ValueError, RecursionError):
        raise RequestError("MCP 工具结果不可序列化。", code="mcp_invalid_result") from None
    if size > _RESULT_LIMIT_BYTES:
        raise RequestError("MCP 工具结果超过 16 KiB 限额。", code="mcp_result_too_large")


def _public_reading(name: str, content: dict, device_id: str) -> dict:
    """只发布当前项目约定的读数，阻止额外字段或错误设备身份进入模型。"""
    field = _READING_FIELDS[name]
    reading = content.get(field)
    if field == "status":
        valid = isinstance(reading, str) and reading in ("normal", "fault")
    elif field == "fault_code":
        valid = isinstance(reading, str) and re.fullmatch(r"[A-Z][A-Z0-9_]{0,63}", reading) is not None
    else:
        valid = (type(reading) in (int, float) and (type(reading) is int or math.isfinite(reading))
                 and (field != "voltage_v" or reading >= 0))
    if (
        not valid or content.get("simulated") is not True
        or content.get("device_id", device_id) != device_id
    ):
        raise RequestError("MCP 模拟读数或设备编号无效。", code="mcp_invalid_result")
    data = {field: reading, "simulated": True,
            "freshness": reading_freshness(name, content.get("sampled_at"))}
    if "device_id" in content:
        data["device_id"] = device_id
    if field in ("temperature_c", "voltage_v") and "unit" in content:
        expected_unit = "°C" if field == "temperature_c" else "V"
        if content["unit"] != expected_unit:
            raise RequestError("MCP 模拟读数单位无效。", code="mcp_invalid_result")
        data["unit"] = expected_unit
    return data


def _adapt_tool(tool: Tool, name: str, source: str, call: Callable[[str, dict], CallToolResult]) -> StructuredTool:
    """把一个授权的发现结果转换为 LangChain 工具并保留其原名和来源。"""
    schema = _checked_schema(tool.input_schema)
    if schema.get("type") != "object" or set(schema.get("properties", {})) != {"device_id"}:
        raise ConfigurationError("MCP 工具输入 Schema 只能声明 device_id 参数。")
    input_validator = Draft202012Validator(schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
    output_schema = _checked_schema(tool.output_schema) if tool.output_schema is not None else None
    output_validator = (
        Draft202012Validator(output_schema, format_checker=Draft202012Validator.FORMAT_CHECKER)
        if output_schema is not None else None
    )
    provenance = {"server": source, "tool": tool.name}

    def invoke(**arguments: Any) -> dict:
        """校验模型参数，用 MCP 原名调用并转换已验证的响应。"""
        try:
            DeviceIdInput.model_validate(arguments)
            input_validator.validate(arguments)
        except (InputValidationError, ValidationError):
            raise RequestError(
                "MCP 工具参数不符合 Schema。", code="invalid_arguments", kind=ErrorKind.INVALID_ARGUMENTS,
            ) from None
        try:
            result = call(tool.name, arguments)
        except ConnectionError:
            raise RequestError(
                "MCP 工具依赖连接失败。", code="mcp_connection", kind=ErrorKind.NETWORK,
            ) from None
        except ProtocolError:
            raise RequestError("MCP 工具协议调用失败。", code="mcp_protocol") from None
        except RequestTimeout:
            raise TimeoutError("MCP 工具超时。") from None
        if result.is_error:
            raise RequestError("MCP 工具执行失败，未获得设备数据。", code="mcp_tool_error")

        content = result.structured_content
        execution = current_execution()
        control = execution.control if execution is not None else None
        if control is not None and control.repo.secure_mode and (
            not isinstance(content, dict) or content.get("device_id") != arguments["device_id"]
        ):
            raise RequestError("Structured MCP device identity required.", code="mcp_invalid_result")
        if isinstance(content, dict):
            _bound_result(content)
        if output_validator is not None and (content is None or not output_validator.is_valid(content)):
            raise RequestError("MCP 工具结果不符合输出 Schema。", code="mcp_invalid_result")
        if isinstance(content, dict):
            return {**_public_reading(tool.name, content, arguments["device_id"]), "mcp_source": provenance.copy()}
        if content is not None or not result.content or not all(
            isinstance(block, TextContent) for block in result.content
        ):
            raise RequestError("MCP 工具返回了不支持的内容。", code="mcp_unsupported_content")
        data = {"text": [block.text for block in result.content], "mcp_source": provenance.copy()}
        _bound_result(data)
        return data

    adapted = StructuredTool.from_function(
        func=invoke, name=name, description=_ALLOWED_TOOLS[tool.name], args_schema=schema,
        metadata={"mcp_source": provenance, "mcp_output_schema": output_schema},
    )
    if convert_to_openai_tool(adapted)["function"]["parameters"] != schema:
        raise ConfigurationError("当前 LLM 工具格式无法完整保留 MCP Schema 约束。")
    return adapted


@contextmanager
def registered_mcp_tools(
    registry: ToolRegistry, tools: Iterable[Tool], call: Callable[[str, dict], CallToolResult],
    *, namespace: str = "mcp_device",
) -> Iterator[dict[str, str]]:
    """按白名单临时注册，预检冲突并在失败或退出时撤销本次注册。"""
    if not re.fullmatch(r"[a-z][a-z0-9_]{0,44}", namespace):
        raise ConfigurationError("MCP 工具命名空间格式无效。")
    selected: dict[str, Tool] = {}
    for tool in tools:
        if tool.name not in _ALLOWED_TOOLS:
            continue
        if tool.annotations is not None and tool.annotations.read_only_hint is False:
            raise ConfigurationError("MCP 工具声明与项目只读授权冲突。")
        previous = selected.setdefault(tool.name, tool)
        if (previous.input_schema, previous.output_schema) != (tool.input_schema, tool.output_schema):
            raise ConfigurationError("MCP Server 重复声明了同名工具的不同 Schema。")
    adapted = [
        _adapt_tool(tool, f"{namespace}__{tool.name}", namespace, call) for tool in selected.values()
    ]
    if any(registry.contains(tool.name) for tool in adapted):
        raise ConfigurationError("MCP 工具名称与已有工具冲突。")
    registered = []
    try:
        for tool in adapted:
            registry.register(tool)
            registered.append(tool.name)
        yield {tool.name: original for tool, original in zip(adapted, selected, strict=True)}
    finally:
        for name in reversed(registered):
            registry.remove(name)
