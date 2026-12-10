"""注册 STM32 诊断示例的 MCP 工具、资源和提示词。"""

from pathlib import Path
from typing import Literal

from mcp import MCPError
from mcp.server import MCPServer
from mcp.server.mcpserver.exceptions import ResourceError, ResourceNotFoundError, ToolError
from mcp.types import INVALID_PARAMS, ToolAnnotations
from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from stm32_diagnostic_agent.mcp_server.prompts import register_prompts
from stm32_diagnostic_agent.tools.devices import (
    DeviceId,
    DeviceRecord,
    MockDeviceDataError,
    load_devices,
)


_DIAGNOSIS_MANUAL = Path("data/knowledge/simulated_startup.md")
_DEVICE_ID = TypeAdapter(DeviceId)


class SimulatedDeviceResult(BaseModel):
    """各工具成功响应共有的设备编号和模拟数据标记。"""

    device_id: DeviceId
    simulated: Literal[True]


class DeviceStatus(SimulatedDeviceResult):
    """描述状态查询成功时的结构化 MCP 结果。"""

    status: Literal["normal", "fault"]


class DeviceVoltage(SimulatedDeviceResult):
    """保存以伏特为单位的模拟供电电压。"""

    voltage_v: float = Field(ge=0, description="模拟供电电压，单位为伏特")
    unit: Literal["V"]


class DeviceTemperature(SimulatedDeviceResult):
    """保存以摄氏度为单位的模拟温度。"""

    temperature_c: float = Field(description="模拟温度，单位为摄氏度")
    unit: Literal["°C"]


class DeviceFaultCode(SimulatedDeviceResult):
    """保存快照中的模拟故障码，NONE 表示样例无故障。"""

    fault_code: str = Field(min_length=1, description="模拟故障码，NONE 表示样例无故障")


def create_server(device_path: str | Path = "data/mock/devices.json") -> MCPServer:
    """创建 Server 并注册工具、资源和提示词，调用时读取指定的模拟快照。"""
    server = MCPServer("stm32-mock-devices")
    read_only = ToolAnnotations(readOnlyHint=True, openWorldHint=False)

    def find_device(device_id: str) -> DeviceRecord | None:
        """在已验证的快照中按编号查找设备，未找到时返回 None。"""
        return next((device for device in load_devices(device_path) if device.device_id == device_id), None)

    def device_for_tool(device_id: str) -> DeviceRecord:
        """按已校验的编号查找设备，文件无效或编号不存在时返回工具错误。"""
        try:
            device = find_device(device_id)
        except MockDeviceDataError:
            raise ToolError("模拟设备数据不可用。") from None
        if device is None:
            raise ToolError("模拟设备不存在。")
        return device

    @server.tool(annotations=read_only)
    def get_device_status(device_id: DeviceId) -> DeviceStatus:
        """根据 SIM-001 格式的模拟设备编号，只读查询运行状态。"""
        device = device_for_tool(device_id)
        return DeviceStatus(device_id=device.device_id, status=device.state, simulated=True)

    @server.tool(annotations=read_only)
    def read_voltage(device_id: DeviceId) -> DeviceVoltage:
        """根据模拟设备编号读取快照中的供电电压，单位为伏特。"""
        device = device_for_tool(device_id)
        return DeviceVoltage(
            device_id=device.device_id, voltage_v=device.voltage_v, unit="V", simulated=True,
        )

    @server.tool(annotations=read_only)
    def read_temperature(device_id: DeviceId) -> DeviceTemperature:
        """根据模拟设备编号读取快照中的温度，单位为摄氏度。"""
        device = device_for_tool(device_id)
        return DeviceTemperature(
            device_id=device.device_id, temperature_c=device.temperature_c, unit="°C", simulated=True,
        )

    @server.tool(annotations=read_only)
    def get_fault_code(device_id: DeviceId) -> DeviceFaultCode:
        """根据模拟设备编号读取故障码，NONE 表示样例无故障。"""
        device = device_for_tool(device_id)
        return DeviceFaultCode(
            device_id=device.device_id, fault_code=device.fault_code, simulated=True,
        )

    @server.resource("stm32://manual/diagnosis", name="diagnosis_manual", mime_type="text/markdown")
    def diagnosis_manual() -> str:
        """读取现有 STM32 启动排查模拟示例，保留原始证据边界。"""
        try:
            return _DIAGNOSIS_MANUAL.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            raise ResourceError("模拟诊断资料不可用。") from None

    @server.resource("stm32://devices/{device_id}/snapshot", mime_type="application/json")
    def device_snapshot(device_id: str) -> dict[str, str | float | bool]:
        """按 SIM-001 格式的设备编号读取完整模拟快照，保留单位字段。"""
        try:
            validated_id = _DEVICE_ID.validate_python(device_id)
        except ValidationError:
            raise MCPError(code=INVALID_PARAMS, message="模拟设备编号格式无效。") from None
        try:
            device = find_device(validated_id)
        except MockDeviceDataError:
            raise ResourceError("模拟设备数据不可用。") from None
        if device is None:
            raise ResourceNotFoundError("模拟设备不存在。")
        return {**device.model_dump(mode="json"), "simulated": True}

    register_prompts(server)
    return server
