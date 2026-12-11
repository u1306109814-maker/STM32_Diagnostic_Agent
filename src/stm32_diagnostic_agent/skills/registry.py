"""发现可信本地目录中的 Skill，只读取 SKILL.md 的 YAML 元数据。"""

import logging
import stat
import unicodedata
from dataclasses import dataclass
from os import stat_result
from pathlib import Path
from typing import BinaryIO

import yaml

from stm32_diagnostic_agent.exceptions import ConfigurationError

_LOGGER = logging.getLogger(__name__)
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_ROOT = Path(".agents/skills")
_MAX_FRONTMATTER_BYTES = 64 * 1024
_OPTIONAL_FIELDS = {"license", "compatibility", "metadata", "allowed-tools"}


class SkillRootError(ConfigurationError):
    """技能根目录不存在、不可访问或越过信任边界。"""


class SkillMetadataError(ConfigurationError):
    """Frontmatter 格式、字段或命名不合法。"""


class SkillConflictError(ConfigurationError):
    """规范化后的技能名称已经注册。"""


class SkillFileError(RuntimeError):
    """技能文件缺失、不可读或路径不在受信任范围。"""


class SkillNotFoundError(KeyError):
    """技能名称尚未注册。"""


@dataclass(frozen=True, slots=True)
class SkillMetadata:
    """保存已校验的名称、描述及供程序内部使用的绝对路径。"""

    name: str
    description: str
    directory: Path
    skill_file: Path


class _MetadataLoader(yaml.SafeLoader):
    """使用安全构造器解析 YAML，拒绝重复或非字符串映射键。"""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict:
        """在构造当前映射前检查键的类型和唯一性。"""
        keys: set[str] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node)
            if not isinstance(key, str) or key in keys:
                raise SkillMetadataError("YAML 映射键必须为互不重复的字符串。")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


def _linked(info: stat_result) -> bool:
    """识别符号链接及 Windows 重解析点，包括目录联接。"""
    return stat.S_ISLNK(info.st_mode) or bool(
        getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
    )


def _read_frontmatter(stream: BinaryIO) -> object:
    """按字节限额读取首个 YAML 块，遇到结束分隔线即停止。"""
    try:
        if stream.readline(9).removeprefix(b"\xef\xbb\xbf").rstrip(b"\r\n") != b"---":
            raise SkillMetadataError("SKILL.md 必须以 Frontmatter 分隔线开头。")
        remaining = _MAX_FRONTMATTER_BYTES
        lines = []
        while line := stream.readline(remaining + 1):
            if len(line) > remaining:
                raise SkillMetadataError("Frontmatter 超过 64 KiB。")
            if line.rstrip(b"\r\n") == b"---":
                return yaml.load(b"".join(lines).decode("utf-8"), Loader=_MetadataLoader)
            lines.append(line)
            remaining -= len(line)
    except OSError:
        raise SkillFileError("SKILL.md 无法读取。") from None
    except SkillMetadataError:
        raise
    except (yaml.YAMLError, ValueError, OverflowError, RecursionError):
        raise SkillMetadataError("Frontmatter 不是可解析的 UTF-8 YAML。") from None
    raise SkillMetadataError("Frontmatter 缺少结束分隔线。")


def _metadata(path: Path, stream: BinaryIO) -> SkillMetadata:
    """校验必填及已知可选字段，只保存名称、描述和路径。"""
    fields = _read_frontmatter(stream)
    if not isinstance(fields, dict) or fields.keys() - {"name", "description"} - _OPTIONAL_FIELDS:
        raise SkillMetadataError("Frontmatter 必须为映射，且仅包含支持的字段。")
    raw_name, description = fields.get("name"), fields.get("description")
    if not isinstance(raw_name, str) or not 1 <= len(raw_name) <= 64:
        raise SkillMetadataError("name 必须是 1 至 64 字符的字符串。")
    name = unicodedata.normalize("NFKC", raw_name)
    if (len(name) > 64 or name != name.lower()
            or any(not part.isalnum() for part in name.split("-"))):
        raise SkillMetadataError("name 仅允许小写字母、数字和分隔用连字符。")
    if raw_name != path.parent.name:
        raise SkillMetadataError("name 必须与技能目录名称精确一致。")
    if not isinstance(description, str) or not description.strip() or len(description) > 1024:
        raise SkillMetadataError("description 必须是非空字符串，且最多 1024 字符。")
    for field in ("license", "allowed-tools", "compatibility"):
        if field in fields and not isinstance(fields[field], str):
            raise SkillMetadataError(f"可选字段 {field} 必须是字符串。")
    if "compatibility" in fields and (not fields["compatibility"].strip()
                                      or len(fields["compatibility"]) > 500):
        raise SkillMetadataError("compatibility 必须是 1 至 500 字符的非空字符串。")
    if "metadata" in fields and (not isinstance(fields["metadata"], dict)
                                 or not all(isinstance(v, str) for v in fields["metadata"].values())):
        raise SkillMetadataError("metadata 必须是字符串到字符串的映射。")
    return SkillMetadata(name, description, path.parent, path)


def _insert(entries: dict[str, SkillMetadata], metadata: SkillMetadata) -> None:
    """将新元数据加入目标表，重复时保留原项。"""
    if metadata.name in entries:
        raise SkillConflictError(f"技能已注册：{metadata.name}")
    entries[metadata.name] = metadata


class SkillRegistry:
    """管理一个项目级本地技能根目录的注册快照。"""

    def __init__(self, root: str | Path = _DEFAULT_ROOT) -> None:
        """保存配置路径，相对路径以源码项目目录为基准。"""
        self._configured_root = Path(root)
        self._skills: dict[str, SkillMetadata] = {}

    def _resolve_root(self) -> Path:
        """解析配置根目录，将不存在和不可访问报告为根目录错误。"""
        configured = _PROJECT_ROOT / self._configured_root
        try:
            info = configured.lstat()
            root = configured.resolve(strict=True)
        except (OSError, RuntimeError, ValueError):
            raise SkillRootError("技能根目录不存在或不可访问。") from None
        if (not stat.S_ISDIR(info.st_mode) or _linked(info)
                or (not self._configured_root.is_absolute() and not root.is_relative_to(_PROJECT_ROOT))):
            raise SkillRootError("技能根目录必须是可信的普通目录。")
        return root

    def _skill_file(self, root: Path, directory: Path) -> Path:
        """校验直属目录和普通文件的路径边界，返回规范路径。"""
        if directory.parent != root or directory.name == "..":
            raise SkillFileError("技能必须位于根目录下的直属子目录。")
        path = directory / "SKILL.md"
        try:
            folder_info = directory.lstat()
            if _linked(folder_info) or not stat.S_ISDIR(folder_info.st_mode):
                raise SkillFileError("技能目录必须是普通目录，禁止目录链接。")
            if directory.resolve(strict=True).parent != root:
                raise SkillFileError("技能目录超出根目录范围。")
            info = path.lstat()
            if _linked(info) or not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
                raise SkillFileError("SKILL.md 必须是技能目录内的普通文件。")
            resolved = path.resolve(strict=True)
            if resolved.parent != directory or resolved.name != "SKILL.md":
                raise SkillFileError("SKILL.md 必须是技能目录内的普通文件。")
        except FileNotFoundError:
            raise SkillFileError("技能目录或 SKILL.md 缺失。") from None
        except OSError:
            raise SkillFileError("技能目录或 SKILL.md 不可访问。") from None
        return resolved

    def _read_skill(self, root: Path, directory: Path) -> SkillMetadata:
        """只读取已经通过路径校验的技能元数据。"""
        path = self._skill_file(root, directory)
        try:
            with path.open("rb") as stream:
                return _metadata(path, stream)
        except OSError:
            raise SkillFileError("SKILL.md 无法读取。") from None

    def _registered_file(self, registered: SkillMetadata) -> Path:
        """在当前根目录重新解析已注册文件，供 Loader 继续校验内容。"""
        path = self._skill_file(self._resolve_root(), registered.directory)
        if path != registered.skill_file:
            raise SkillMetadataError("已注册技能路径发生变化，请重新发现并激活。")
        return path

    def discover(self) -> tuple[SkillMetadata, ...]:
        """扫描并替换目录快照。根目录失败时保留上一份快照。"""
        root = self._resolve_root()
        try:
            directories = sorted(root.iterdir(), key=lambda path: path.name)
        except OSError:
            raise SkillRootError("无法枚举技能根目录。") from None
        found: dict[str, SkillMetadata] = {}
        for directory in directories:
            try:
                info = directory.lstat()
                if _linked(info) or stat.S_ISDIR(info.st_mode):
                    _insert(found, self._read_skill(root, directory))
            except OSError:
                _LOGGER.warning("跳过 Skill %r [SkillFileError]：目录项不可访问。", directory.name)
            except (SkillFileError, SkillMetadataError, SkillConflictError) as error:
                _LOGGER.warning("跳过 Skill %r [%s]：%s", directory.name, type(error).__name__, error)
        self._skills = found
        return self.list_skills()

    def register(self, directory: str | Path) -> SkillMetadata:
        """注册指定技能目录。相对路径以技能根目录为基准，重复时抛错。"""
        root = self._resolve_root()
        metadata = self._read_skill(root, root / Path(directory))
        _insert(self._skills, metadata)
        return metadata

    def get(self, name: str) -> SkillMetadata:
        """按规范化后的技能名查询；不存在时抛出 SkillNotFoundError。"""
        try:
            return self._skills[unicodedata.normalize("NFKC", name)]
        except KeyError:
            raise SkillNotFoundError("技能未注册。") from None

    def list_skills(self) -> tuple[SkillMetadata, ...]:
        """返回按名称排序的不可变快照。"""
        return tuple(self._skills[name] for name in sorted(self._skills))

    def build_catalog(self) -> list[dict[str, str]]:
        """构建供模型使用的名称和描述列表。"""
        return [{"name": skill.name, "description": skill.description} for skill in self.list_skills()]
