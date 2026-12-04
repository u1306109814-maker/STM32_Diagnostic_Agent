"""离线验证工具白名单、模拟设备参数和知识检索结果。"""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest
from langchain_core.tools import StructuredTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import ValidationError

from stm32_diagnostic_agent.rag.result_control import ControlledResults, RankedChunk
from stm32_diagnostic_agent.rag.retrieval import RetrievalResult
from stm32_diagnostic_agent.rag.vector_store import VectorStoreError
from stm32_diagnostic_agent.tools.catalog import create_tool_registry
from stm32_diagnostic_agent.tools.devices import MockDeviceDataError, load_devices
from stm32_diagnostic_agent.tools.knowledge import create_knowledge_tool
from stm32_diagnostic_agent.tools.registry import ToolRegistry


def test_registry_operations_and_schema():
    """注册表按固定名称查找，拒绝无效或重复注册，并可生成 Schema。"""
    registry = create_tool_registry()
    assert [tool.name for tool in registry.list_tools()] == [
        "get_device_id", "read_temperature", "read_voltage", "read_fault_code", "search_knowledge",
    ]
    assert registry.contains("read_temperature")
    tool = registry.get("read_temperature")
    schema = convert_to_openai_tool(tool)["function"]
    assert schema["parameters"]["required"] == ["device_id"]
    assert schema["parameters"]["properties"]["device_id"]["pattern"] == r"^SIM-[0-9]{3}$"
    snapshot = registry.list_tools()
    snapshot.clear()
    assert len(registry.list_tools()) == 5
    with pytest.raises(ValueError, match="已注册"):
        registry.register(tool)
    with pytest.raises(ValueError, match="工具名"):
        registry.register(tool.model_copy(update={"name": "invalid name"}))
    with pytest.raises(TypeError):
        registry.register(lambda: None)
    assert registry.remove("read_temperature") is tool
    assert not registry.contains("read_temperature")
    with pytest.raises(KeyError):
        registry.get("read_temperature")
    with pytest.raises(KeyError):
        registry.remove("read_temperature")
    assert not ToolRegistry().list_tools()


def test_device_tools():
    """直接读取正常、故障和不存在设备，核对结果状态和单位。"""
    registry = create_tool_registry()
    first = registry.get("get_device_id").invoke({"device_name": " 控制板 A "})
    assert first["device_id"] == "SIM-001" and first["simulated"] is True
    assert first["device_state"] == "normal"
    temperature = registry.get("read_temperature").invoke({"device_id": "SIM-002"})
    assert temperature["temperature_c"] == 87.6 and temperature["unit"] == "°C"
    assert temperature["device_state"] == "fault"
    voltage = registry.get("read_voltage").invoke({"device_id": "SIM-003"})
    assert voltage["voltage_v"] == 2.5 and voltage["unit"] == "V"
    assert registry.get("read_fault_code").invoke({"device_id": "SIM-002"})["fault_code"] == "MOCK_OVERTEMP"
    assert registry.get("read_fault_code").invoke({"device_id": "SIM-001"})["fault_code"] == "NONE"
    assert registry.get("read_voltage").invoke({"device_id": "SIM-999"}) == {
        "status": "not_found", "simulated": True, "device_id": "SIM-999",
    }
    assert registry.get("get_device_id").invoke({"device_name": "未知"})["status"] == "not_found"


@pytest.mark.parametrize(("tool", "args"), [
    ("get_device_id", {"device_name": " "}), ("read_temperature", {"device_id": 1}),
    ("read_voltage", {"device_id": "001"}), ("read_fault_code", {"device_id": "SIM-001", "extra": 1}),
    ("search_knowledge", {"query": ""}), ("search_knowledge", {"query": "Q", "mode": "bad"}),
    ("search_knowledge", {"query": "Q", "source": "   "}),
])
def test_invalid_arguments(tool, args, tmp_path):
    """在尝试访问不存在的数据文件或真实知识库之前拒绝非法参数。"""
    with pytest.raises(ValidationError):
        create_tool_registry(tmp_path / "missing.json").get(tool).invoke(args)


@pytest.mark.parametrize("kind", ["missing", "corrupt", "non_mock", "duplicate"])
def test_bad_simulated_data(tmp_path, kind):
    """缺失、损坏、来源标记错误或重复设备的数据不能作为模拟结果。"""
    path = tmp_path / "devices.json"
    sample = json.loads(Path("data/mock/devices.json").read_text(encoding="utf-8"))
    if kind == "corrupt":
        path.write_text("{", encoding="utf-8")
    if kind == "non_mock":
        path.write_text(json.dumps({**sample, "simulated": False}), encoding="utf-8")
    if kind == "duplicate":
        sample["devices"].append(sample["devices"][0])
        path.write_text(json.dumps(sample), encoding="utf-8")
    with pytest.raises(MockDeviceDataError):
        load_devices(path)


def test_knowledge_tool_contract():
    """知识工具转发过滤并保留原始块、Metadata 和回退状态。"""
    hit = RetrievalResult("chunk-1", "原始资料", 0.1, {"source": "mock.md", "page": None})
    chunk = RankedChunk(hit, 1)
    retrieve = Mock(return_value=ControlledResults([chunk], [chunk], [chunk], 4, "fallback", "timeout"))
    tool = create_knowledge_tool(retrieve)
    assert isinstance(tool, StructuredTool)
    output = tool.invoke({"query": " 调试 ", "mode": "keyword", "chip_model": "STM32G0"})
    retrieve.assert_called_once_with("调试", "keyword", {"chip_model": "STM32G0"})
    assert output["status"] == "ok" and output["rerank_error_code"] == "timeout"
    assert output["rerank_status"] == "fallback"
    assert output["results"][0]["hit"] == {
        "chunk_id": "chunk-1", "text": "原始资料", "metadata": {"source": "mock.md", "page": None},
        "score": 0.1, "score_type": "squared_l2_distance",
    }
    retrieve.return_value = ControlledResults([chunk], [chunk], [], 0, "disabled")
    assert tool.invoke({"query": "Q"})["status"] == "filtered"
    retrieve.return_value = ControlledResults([], [], [], 0, "empty")
    assert tool.invoke({"query": "Q"})["status"] == "empty"
    retrieve.side_effect = VectorStoreError("测试错误")
    with pytest.raises(VectorStoreError):
        tool.invoke({"query": "Q"})


def test_default_knowledge_tool_reads_existing_chroma(tmp_path, monkeypatch):
    """用临时 Chroma 验证默认接线、来源过滤和现有结果控制。"""
    from langchain_core.documents import Document

    from stm32_diagnostic_agent.rag.rerank_settings import ResultControls
    from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingSettings
    from stm32_diagnostic_agent.rag.vector_store import ChromaIndex
    from stm32_diagnostic_agent.tools import knowledge

    settings = EmbeddingSettings(api_key="test-key", base_url="https://mock.invalid", model="mock-embedding")
    storage = ChromaSettings(persist_directory=tmp_path / "index")
    embedding = Mock()
    embedding.embed_documents.return_value = [[1.0, 0.0], [0.0, 1.0]]
    index = ChromaIndex(storage, embedding, settings)
    index.upsert_documents([
        Document(id="one", page_content="模拟串口启动", metadata={"source": "a.md", "section_path": ["甲"]}),
        Document(id="two", page_content="模拟串口停止", metadata={"source": "b.md"}),
    ])
    monkeypatch.setattr(knowledge, "load_rag_settings", lambda: (settings, storage))
    monkeypatch.setattr(knowledge, "load_rerank_settings", lambda: (ResultControls(), None))
    monkeypatch.setattr(knowledge, "EmbeddingClient", lambda _: embedding)
    result = create_knowledge_tool().invoke({"query": "串口", "mode": "keyword", "source": "a.md"})
    assert result["status"] == "ok" and result["rerank_status"] == "disabled"
    assert [row["hit"]["chunk_id"] for row in result["results"]] == ["one"]
    assert result["results"][0]["hit"]["metadata"]["section_path"] == ["甲"]
    embedding.embed_query.assert_not_called()
    assert index.count() == 2
