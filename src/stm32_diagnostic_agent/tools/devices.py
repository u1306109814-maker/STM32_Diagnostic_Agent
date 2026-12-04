"""从本地 JSON 提供只读模拟设备工具及严格参数定义。"""

import json
from pathlib import Path
from typing import Annotated, Literal

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

DeviceName = Annotated[str, Field(min_length=1, max_length=80, description="模拟设备名称")]
DeviceId = Annotated[str, Field(pattern=r"^SIM-[0-9]{3}$", description="模拟编号，格式 SIM-001")]


class DeviceNameInput(BaseModel):
    """根据名称查模拟设备。"""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, strict=True)
    device_name: DeviceName


class DeviceIdInput(BaseModel):
    """根据编号查模拟设备。"""

    model_config = ConfigDict(extra="forbid", strict=True)
    device_id: DeviceId


class DeviceRecord(BaseModel):
    """保存单条模拟设备快照及明确的单位字段。"""

    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    device_id: DeviceId
    device_name: DeviceName
    state: Literal["normal", "fault"]
    temperature_c: float
    voltage_v: float = Field(ge=0)
    fault_code: str = Field(min_length=1)


class MockDeviceDataError(RuntimeError):
    """模拟数据不可用或结构不合法。"""


def load_devices(path: str | Path) -> list[DeviceRecord]:
    """读取并校验模拟设备列表，拒绝重复名称、重复编号或非模拟数据。"""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if data.get("simulated") is not True or not isinstance(data.get("devices"), list):
            raise ValueError
        devices = [DeviceRecord.model_validate(item) for item in data["devices"]]
        if (len(devices) != len({item.device_id for item in devices})
                or len(devices) != len({item.device_name for item in devices})):
            raise ValueError
    except (OSError, ValueError, TypeError, AttributeError):
        raise MockDeviceDataError("模拟设备数据无法读取或格式无效") from None
    return devices


def create_device_tools(path: str | Path = "data/mock/devices.json") -> list[StructuredTool]:
    """创建四个设备工具，实际读取在工具调用时进行。"""
    def get_device_id(device_name: str) -> dict:
        """按完整模拟设备名称查编号，返回名称、设备状态及编号。"""
        for item in load_devices(path):
            if item.device_name == device_name:
                return {"status": "ok", "simulated": True, "device_id": item.device_id,
                        "device_name": item.device_name, "device_state": item.state}
        return {"status": "not_found", "simulated": True, "device_name": device_name}

    def read_value(device_id: str, field: str, unit: str | None = None) -> dict:
        """从模拟快照中返回已选字段，未找到时返回明确的业务状态。"""
        for item in load_devices(path):
            if item.device_id == device_id:
                result = {"status": "ok", "simulated": True, "device_id": device_id,
                          "device_name": item.device_name, "device_state": item.state,
                          field: item.model_dump()[field]}
                if unit is not None:
                    result["unit"] = unit
                return result
        return {"status": "not_found", "simulated": True, "device_id": device_id}

    def read_temperature(device_id: str) -> dict:
        """按模拟设备编号读取温度，单位为摄氏度。"""
        return read_value(device_id, "temperature_c", "°C")

    def read_voltage(device_id: str) -> dict:
        """按模拟设备编号读取供电电压，单位为伏特。"""
        return read_value(device_id, "voltage_v", "V")

    def read_fault_code(device_id: str) -> dict:
        """按模拟设备编号读取模拟故障码，NONE 表示样例无故障。"""
        return read_value(device_id, "fault_code")

    return [StructuredTool.from_function(fn, args_schema=schema) for fn, schema in (
        (get_device_id, DeviceNameInput), (read_temperature, DeviceIdInput),
        (read_voltage, DeviceIdInput), (read_fault_code, DeviceIdInput),
    )]
