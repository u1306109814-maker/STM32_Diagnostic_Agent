"""在单个任务内加载已注册的 Skill 指令和获准读取的文本参考资料。"""

import stat
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from typing import BinaryIO

from stm32_diagnostic_agent.exceptions import ConfigurationError

from .registry import SkillFileError, SkillMetadata, SkillMetadataError, SkillRegistry, _linked, _metadata

_TEXT_SUFFIXES = {".md", ".txt"}


class SkillAccessError(PermissionError):
    """本任务没有对应技能的资源授权，或请求的路径越界。"""


class SkillContentError(SkillFileError):
    """技能正文或参考资料的类型、大小或文本编码不符合约束。"""


@dataclass(frozen=True, slots=True)
class ActivatedSkill:
    """返回规范化技能名称及 Markdown 正文，由调用方决定用途。"""

    name: str
    body: str


def _read_text(stream: BinaryIO, limit: int, label: str, *, encoding: str = "utf-8") -> str:
    """最多读取限额加一字节，超限或解码失败时不返回部分内容。"""
    try:
        content = stream.read(limit + 1)
    except OSError:
        raise SkillFileError(f"{label}无法读取。") from None
    if len(content) > limit:
        raise SkillContentError(f"{label}超过 {limit} 字节限制。")
    try:
        return content.decode(encoding)
    except UnicodeError:
        raise SkillContentError(f"{label}必须是有效的 UTF-8 文本。") from None


def _reference_path(directory: Path, relative_path: str) -> Path:
    """校验相对路径及每一层目录，返回技能内的常规文本文件。"""
    parts = relative_path.split("/")
    if (len(parts) < 2 or parts[0] != "references" or any(
        not part or part in {".", ".."} or part.endswith((" ", "."))
        or PureWindowsPath(part).is_reserved()
        or any(ord(char) < 32 or char in '\\:<>"|?*' for char in part)
        for part in parts
    )):
        raise SkillAccessError("只能读取 references/ 下使用正斜杠的技能相对路径。")
    if Path(parts[-1]).suffix.lower() not in _TEXT_SUFFIXES:
        raise SkillContentError("仅支持 .md 和 .txt 参考文件。")

    path = directory
    try:
        for segment in parts[:-1]:
            path = path / segment
            info = path.lstat()
            if _linked(info) or not stat.S_ISDIR(info.st_mode):
                raise SkillAccessError("参考资料路径必须使用普通目录，禁止目录链接。")
        path = path / parts[-1]
        info = path.lstat()
        if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
            raise SkillAccessError("参考资料必须是普通文件，禁止文件链接。")
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(directory / "references"):
            raise SkillAccessError("参考资料路径超出技能 references 目录。")
    except SkillAccessError:
        raise
    except FileNotFoundError:
        raise SkillFileError("参考资料文件不存在。") from None
    except (OSError, ValueError, RuntimeError):
        raise SkillFileError("参考资料路径不可访问。") from None
    return resolved


class SkillLoader:
    """每个任务使用独立 Loader，成功显式激活后才授予对应技能的参考资料读取权。"""

    def __init__(
        self, registry: SkillRegistry, *, max_body_bytes: int = 32 * 1024,
        max_resource_bytes: int = 64 * 1024,
    ) -> None:
        """注入注册表并设置单次正文和参考文件的字节限额。"""
        for limit in (max_body_bytes, max_resource_bytes):
            if type(limit) is not int or not 0 < limit < sys.maxsize:
                raise ConfigurationError("Skill 读取限额必须是可表示的正整数字节数。")
        self._registry = registry
        self._max_body_bytes = max_body_bytes
        self._max_resource_bytes = max_resource_bytes
        self._activated: dict[str, SkillMetadata] = {}

    @contextmanager
    def _open_registered(self, registered: SkillMetadata) -> Iterator[BinaryIO]:
        """复核当前路径与元数据，并从同一打开的文件继续读取正文。"""
        path = self._registry._registered_file(registered)
        try:
            stream = path.open("rb")
        except OSError:
            raise SkillFileError("SKILL.md 无法读取。") from None
        with stream:
            if _metadata(path, stream) != registered:
                raise SkillMetadataError("已注册技能元数据发生变化，请重新发现并激活。")
            yield stream

    def activate(self, name: str) -> ActivatedSkill:
        """显式加载指定技能正文，成功后为本任务授予该技能资源访问权。"""
        registered = self._registry.get(name)
        self._activated.pop(registered.name, None)
        with self._open_registered(registered) as stream:
            body = _read_text(stream, self._max_body_bytes, "技能正文")
        if not body.strip():
            raise SkillContentError("技能正文为空。")
        self._activated[registered.name] = registered
        return ActivatedSkill(registered.name, body)

    def read_resource(self, name: str, relative_path: str) -> str:
        """按需读取本任务已激活技能的一份 UTF-8 参考资料。"""
        registered = self._registry.get(name)
        if self._activated.get(registered.name) != registered:
            raise SkillAccessError("当前任务未激活该技能或注册信息已更新，请先激活。")
        with self._open_registered(registered):
            path = _reference_path(registered.directory, relative_path)
        try:
            with path.open("rb") as stream:
                return _read_text(stream, self._max_resource_bytes, "参考资料", encoding="utf-8-sig")
        except FileNotFoundError:
            raise SkillFileError("参考资料文件不存在。") from None
        except OSError:
            raise SkillFileError("参考资料文件无法读取。") from None
