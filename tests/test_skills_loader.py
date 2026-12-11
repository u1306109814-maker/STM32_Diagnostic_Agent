"""验证任务级技能激活、按需读取及本地文件边界。"""

import os
from pathlib import Path

import pytest

from stm32_diagnostic_agent.exceptions import ConfigurationError
from stm32_diagnostic_agent.skills import (
    ActivatedSkill,
    SkillAccessError,
    SkillContentError,
    SkillFileError,
    SkillLoader,
    SkillMetadataError,
    SkillNotFoundError,
    SkillRegistry,
)

_NAME = "stm32-uart-diagnosis"
_REFERENCE = "references/uart-checklist.md"
_HEADER = b"---\r\nname: test-skill\r\ndescription: Test skill\r\n---\r\n"
_BODY = b"\r\n# Test body\r\n\r\n---\r\nText.\r\n"


@pytest.fixture
def local_skill(tmp_path):
    """提供带 CRLF 和 BOM 的本地技能与一份文本参考资料。"""
    directory = tmp_path / "skills" / "test-skill"
    reference = directory / "references" / "guide.txt"
    reference.parent.mkdir(parents=True)
    skill_file = directory / "SKILL.md"
    skill_file.write_bytes(b"\xef\xbb\xbf" + _HEADER + _BODY)
    reference.write_bytes(b"\xef\xbb\xbfReference text.\n")
    registry = SkillRegistry(directory.parent)
    registry.discover()
    return registry, skill_file, reference


def test_project_activation_and_reference_only_open_requested_files(monkeypatch):
    """验证仓库内 UART 技能的三层加载和实际打开的文件。"""
    registry = SkillRegistry()
    original_open = Path.open
    opened = []

    def track_open(self, *args, **kwargs):
        """记录实际打开的文件，再按原参数打开。"""
        opened.append(self)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", track_open)
    skills = registry.discover()
    assert opened == sorted(skill.skill_file for skill in skills)
    assert [skill.name for skill in skills] == ["stm32-dma-diagnosis", "stm32-power-diagnosis", _NAME]
    assert all(set(entry) == {"name", "description"} for entry in registry.build_catalog())
    opened.clear()

    loader = SkillLoader(registry)
    result = loader.activate(_NAME)
    uart = registry.get(_NAME)
    assert result.name == _NAME and result.body.lstrip().startswith("# STM32 UART 接收诊断")
    assert "description:" not in result.body and _REFERENCE in result.body
    assert opened == [uart.skill_file]
    opened.clear()

    assert loader.read_resource(_NAME, _REFERENCE).startswith("# STM32 UART 接收故障排查清单")
    assert opened == [uart.skill_file, uart.directory / _REFERENCE]
    opened.clear()
    with pytest.raises(SkillAccessError, match="未激活"):
        loader.read_resource("stm32-power-diagnosis", "references/power-checklist.md")
    assert opened == []


def test_body_split_repeat_activation_and_task_isolation(local_skill):
    """正文保留内部 Markdown 分隔线，重复激活返回单份结果。"""
    registry, _, _ = local_skill
    first = SkillLoader(registry)
    second = SkillLoader(registry)
    with pytest.raises(SkillAccessError, match="未激活"):
        first.read_resource("test-skill", "references/guide.txt")
    expected = ActivatedSkill("test-skill", _BODY.decode())
    assert first.activate("test-skill") == first.activate("test-skill") == expected
    assert first.read_resource("test-skill", "references/guide.txt") == "Reference text.\n"
    with pytest.raises(SkillAccessError, match="未激活"):
        second.read_resource("test-skill", "references/guide.txt")
    with pytest.raises(SkillNotFoundError):
        second.activate("missing")


@pytest.mark.parametrize(("changed", "error"), [
    (None, SkillFileError),
    (_HEADER.replace(b"test-skill", b"wrong-name") + _BODY, SkillMetadataError),
    (_HEADER.replace(b"Test skill", b"Changed description") + _BODY, SkillMetadataError),
    (b"---\nname: test-skill\nnot a closing delimiter\n", SkillMetadataError),
])
def test_revalidates_registered_file_before_activation_and_resource(local_skill, changed, error):
    """注册后的删除、身份变化和格式损坏不会继续使用旧授权。"""
    registry, skill_file, _ = local_skill
    loader = SkillLoader(registry)
    loader.activate("test-skill")
    if changed is None:
        skill_file.unlink()
    else:
        skill_file.write_bytes(changed)
    with pytest.raises(error):
        loader.read_resource("test-skill", "references/guide.txt")
    with pytest.raises(error):
        loader.activate("test-skill")
    with pytest.raises(SkillAccessError, match="未激活"):
        loader.read_resource("test-skill", "references/guide.txt")


def test_refresh_with_changed_description_requires_new_activation(local_skill):
    """注册信息刷新后，旧任务需要显式激活新的元数据。"""
    registry, skill_file, _ = local_skill
    loader = SkillLoader(registry)
    loader.activate("test-skill")
    skill_file.write_bytes(_HEADER.replace(b"Test skill", b"New description") + b"# Updated")
    registry.discover()
    with pytest.raises(SkillAccessError, match="已更新"):
        loader.read_resource("test-skill", "references/guide.txt")
    assert loader.activate("test-skill").body == "# Updated"
    assert loader.read_resource("test-skill", "references/guide.txt") == "Reference text.\n"


@pytest.mark.parametrize("path", [
    "/tmp/guide.txt", "C:/guide.txt", "C:guide.txt", "//server/share/guide.txt",
    "../other/references/guide.txt", "references/../../other/references/guide.txt",
    "references/../SKILL.md", "references\\..\\guide.txt", "references//guide.txt",
    "references/./guide.txt", "references/.. /guide.txt", "references/guide.txt:stream.md",
    "references/NUL.txt", "scripts/guide.txt", "assets/guide.txt",
])
def test_invalid_resource_paths_are_refused(local_skill, path):
    """拒绝绝对路径、跨技能穿越、Windows 别名和非 references 路径。"""
    registry, _, _ = local_skill
    loader = SkillLoader(registry)
    loader.activate("test-skill")
    with pytest.raises(SkillAccessError):
        loader.read_resource("test-skill", path)


def test_blocks_real_directory_links_and_hardlinks_before_opening(local_skill, tmp_path, monkeypatch):
    """Windows 目录联接、POSIX 目录链接及文件硬链接都无法读到根外文件。"""
    registry, skill_file, reference = local_skill
    loader = SkillLoader(registry)
    loader.activate("test-skill")
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = outside / "private.txt"
    secret.write_text("Private external text", encoding="utf-8")
    junction = reference.parent / "foreign"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(junction))
    else:
        junction.symlink_to(outside, target_is_directory=True)
    (reference.parent / "hard.txt").hardlink_to(secret)
    original_open = Path.open

    def guard_open(self, *args, **kwargs):
        """必须在打开越界资源前拒绝请求。"""
        assert self == skill_file.resolve()
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard_open)
    for path in ("references/foreign/private.txt", "references/hard.txt"):
        with pytest.raises(SkillAccessError, match="链接"):
            loader.read_resource("test-skill", path)


def test_resource_type_missing_and_encoding_errors(local_skill):
    """按类型、存在性及编码报告明确错误。"""
    registry, _, reference = local_skill
    loader = SkillLoader(registry)
    loader.activate("test-skill")
    with pytest.raises(SkillFileError, match="不存在"):
        loader.read_resource("test-skill", "references/missing.md")
    with pytest.raises(SkillContentError, match="仅支持"):
        loader.read_resource("test-skill", "references/program.py")
    reference.write_bytes(b"\xff\xfe")
    with pytest.raises(SkillContentError, match="UTF-8"):
        loader.read_resource("test-skill", "references/guide.txt")


def test_byte_limits_apply_to_body_and_resource_without_truncation(local_skill):
    """使用多字节 UTF-8 校验精确字节边界，不披露正文及资源片段。"""
    registry, skill_file, reference = local_skill
    content = "各字节".encode()
    skill_file.write_bytes(_HEADER + content)
    reference.write_bytes(content)
    exact = SkillLoader(registry, max_body_bytes=len(content), max_resource_bytes=len(content))
    assert exact.activate("test-skill").body == "各字节"
    assert exact.read_resource("test-skill", "references/guide.txt") == "各字节"
    limited = SkillLoader(registry, max_body_bytes=len(content) - 1)
    with pytest.raises(SkillContentError, match="字节限制") as failure:
        limited.activate("test-skill")
    assert "各字节" not in str(failure.value)
    with pytest.raises(SkillAccessError):
        limited.read_resource("test-skill", "references/guide.txt")
    resource_limited = SkillLoader(registry, max_resource_bytes=len(content) - 1)
    resource_limited.activate("test-skill")
    with pytest.raises(SkillContentError, match="字节限制"):
        resource_limited.read_resource("test-skill", "references/guide.txt")
    with pytest.raises(ConfigurationError):
        SkillLoader(registry, max_body_bytes=0)


def test_body_encoding_and_unreadable_file_are_sanitized(local_skill, monkeypatch):
    """正文及操作系统错误内容不进入公开异常。"""
    registry, skill_file, _ = local_skill
    loader = SkillLoader(registry)
    skill_file.write_bytes(_HEADER + b"\xff")
    with pytest.raises(SkillContentError, match="UTF-8"):
        loader.activate("test-skill")

    def deny_open(self, *args, **kwargs):
        """用虚假内部错误文本模拟文件读失败。"""
        raise PermissionError("private system detail")

    monkeypatch.setattr(Path, "open", deny_open)
    with pytest.raises(SkillFileError, match="无法读取") as failure:
        loader.activate("test-skill")
    assert "private system detail" not in str(failure.value)
