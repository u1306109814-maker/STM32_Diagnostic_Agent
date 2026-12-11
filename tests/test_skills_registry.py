"""离线验证本地 Skill 注册表的发现、校验与路径边界。"""

import logging
import os
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from stm32_diagnostic_agent.skills import (
    SkillConflictError,
    SkillFileError,
    SkillMetadataError,
    SkillNotFoundError,
    SkillRegistry,
    SkillRootError,
)


def _skill(root: Path, directory: str, fields: str | None = None) -> Path:
    """在测试目录写入一个技能文件并返回路径。"""
    path = root / directory / "SKILL.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = f"name: {directory}\ndescription: Test description"
    path.write_text(f"---\n{fields}\n---\n\n# Private skill body\n", encoding="utf-8")
    return path


def test_project_root_and_catalog_from_another_working_directory(tmp_path, monkeypatch):
    """默认根目录独立于当前工作目录，目录条目仅提供名称和描述。"""
    monkeypatch.chdir(tmp_path)
    registry = SkillRegistry()
    names = ["stm32-dma-diagnosis", "stm32-power-diagnosis", "stm32-uart-diagnosis"]
    skills = registry.discover()
    assert [skill.name for skill in skills] == names
    assert SkillRegistry(".agents/skills").discover() == skills
    dma = registry.get(names[0])
    assert dma.directory.is_absolute() and dma.skill_file == dma.directory / "SKILL.md"
    assert "搬运" in dma.description
    with pytest.raises(FrozenInstanceError):
        dma.name = "modified"
    with pytest.raises(SkillNotFoundError):
        registry.get("missing")
    catalog = registry.build_catalog()
    assert catalog == [{"name": skill.name, "description": skill.description} for skill in skills]
    catalog[0]["name"] = "modified"
    assert registry.build_catalog()[0]["name"] == names[0]


def test_rescan_replaces_snapshot_and_discovers_added_files(tmp_path):
    """重复扫描无重复项，新增、更新、删除均反映在下一次快照中。"""
    first = _skill(tmp_path, "z-legacy")
    registry = SkillRegistry(tmp_path)
    startup = registry.discover()
    assert [item.name for item in startup] == ["z-legacy"]
    assert registry.discover() == startup
    _skill(tmp_path, "a-added")
    _skill(tmp_path, "z-legacy", "name: z-legacy\ndescription: Updated description")
    assert [item.name for item in registry.discover()] == ["a-added", "z-legacy"]
    assert registry.get("z-legacy").description == "Updated description"
    first.unlink()
    assert [item.name for item in registry.discover()] == ["a-added"]


def test_empty_missing_and_unreadable_root(tmp_path, monkeypatch):
    """空目录有效，根目录丢失或无法枚举则提供根目录错误。"""
    assert SkillRegistry(tmp_path).discover() == ()
    with pytest.raises(SkillRootError):
        SkillRegistry(tmp_path / "missing").discover()
    _skill(tmp_path, "valid")
    registry = SkillRegistry(tmp_path)
    previous = registry.discover()

    def deny_listing(self):
        """模拟根目录列表权限丢失。"""
        raise PermissionError("private root data")

    monkeypatch.setattr(Path, "iterdir", deny_listing)
    with pytest.raises(SkillRootError, match="无法枚举"):
        registry.discover()
    assert registry.list_skills() == previous


@pytest.mark.parametrize(("directory", "fields"), [
    ("bad", "name: bad\ndescription: [private-unclosed"),
    ("bad", "name: bad"),
    ("bad", "description: Missing name"),
    ("bad", "name: 42\ndescription: Test description"),
    ("bad", "name: bad\ndescription: 42"),
    ("bad", "name: bad\ndescription: '   '"),
    ("bad", "name: bad\ndescription: " + "x" * 1025),
    ("a" * 65, "name: " + "a" * 65 + "\ndescription: Test description"),
    ("mixed-Case", "name: mixed-Case\ndescription: Test description"),
    ("bad--name", "name: bad--name\ndescription: Test description"),
    ("bad_name", "name: bad_name\ndescription: Test description"),
    ("bad", "name: mismatched\ndescription: Test description"),
    ("bad", "name: bad\nname: bad\ndescription: Test description"),
    ("bad", "name: bad\ndescription: !!python/object:builtins.object {}"),
    ("bad", "name: bad\ndescription: Test description\nmetadata: {owner: 42}"),
])
def test_invalid_metadata_is_isolated(tmp_path, caplog, directory, fields):
    """无效技能不影响合法技能，警告不带 YAML 片段或正文。"""
    _skill(tmp_path, directory, fields)
    _skill(tmp_path, "valid")
    registry = SkillRegistry(tmp_path)
    with pytest.raises(SkillMetadataError):
        registry.register(directory)
    with caplog.at_level(logging.WARNING):
        assert [item.name for item in registry.discover()] == ["valid"]
    assert "SkillMetadataError" in caplog.text
    assert "private-unclosed" not in caplog.text and "Private skill body" not in caplog.text


def test_optional_fields_and_only_frontmatter_is_consumed(tmp_path, monkeypatch):
    """可选字段不披露，发现不会打开参考资料或解码正文。"""
    skill_file = _skill(tmp_path, "valid", """name: valid
description: >-
  First line
  second line
license: MIT
compatibility: Python host
allowed-tools: Read
metadata:
  owner: Example""")
    with skill_file.open("ab") as stream:
        stream.write(b"\xff\xfe")
    reference = skill_file.parent / "references" / "secret.txt"
    reference.parent.mkdir()
    reference.write_text("private reference", encoding="utf-8")
    original_open = Path.open
    opened = []

    def tracked_open(self, *args, **kwargs):
        """记录技能发现实际打开的文件。"""
        opened.append(self)
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", tracked_open)
    registry = SkillRegistry(tmp_path)
    registry.discover()
    assert opened == [skill_file.resolve()]
    assert registry.build_catalog() == [{"name": "valid", "description": "First line second line"}]


def test_missing_unreadable_and_oversized_metadata(tmp_path, monkeypatch, caplog):
    """区分缺失、读取错误和超限，不把异常原始文本带入日志。"""
    (tmp_path / "missing").mkdir()
    _skill(tmp_path, "unreadable")
    _skill(tmp_path, "oversized", "name: oversized\n# " + "x" * (64 * 1024))
    _skill(tmp_path, "valid")
    original_open = Path.open

    def deny_open(self, *args, **kwargs):
        """模拟文件本身的读取权限错误。"""
        if self.parent.name == "unreadable":
            raise PermissionError("private file data")
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", deny_open)
    registry = SkillRegistry(tmp_path)
    with pytest.raises(SkillFileError, match="缺失"):
        registry.register("missing")
    with pytest.raises(SkillFileError, match="无法读取"):
        registry.register("unreadable")
    with caplog.at_level(logging.WARNING):
        assert [item.name for item in registry.discover()] == ["valid"]
    assert "SkillFileError" in caplog.text and "64 KiB" in caplog.text
    assert "private file data" not in caplog.text


def test_duplicate_normalized_names_and_explicit_registration(tmp_path, caplog):
    """兼容字符归一到同一键，扫描按原目录名排序并保留先者。"""
    _skill(tmp_path, "\uff53ame", "name: \uff53ame\ndescription: Second candidate")
    first = _skill(tmp_path, "same")
    registry = SkillRegistry(tmp_path)
    with caplog.at_level(logging.WARNING):
        assert [item.name for item in registry.discover()] == ["same"]
    assert registry.get("\uff53ame").skill_file == first.resolve()
    assert "SkillConflictError" in caplog.text
    with pytest.raises(SkillConflictError):
        registry.register("\uff53ame")
    assert registry.get("same").skill_file == first.resolve()
    assert SkillRegistry(tmp_path).register(first.parent) == registry.get("same")


def test_rejects_outside_paths_and_directory_links(tmp_path, monkeypatch):
    """越界路径和真实目录链接应在打开 SKILL.md 前被拒绝。"""
    root = tmp_path / "skills"
    _skill(root, "valid")
    outside = _skill(tmp_path, "outside").parent
    link = root / "outside"
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(link))
    else:
        link.symlink_to(outside, target_is_directory=True)
    original_open = Path.open

    def reject_open(self, *args, **kwargs):
        """当注册表尝试读取越界路径时直接失败。"""
        assert self.parent.name == "valid"
        return original_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reject_open)
    registry = SkillRegistry(root)
    for path in (outside, "../outside", link):
        with pytest.raises(SkillFileError):
            registry.register(path)
    assert [item.name for item in registry.discover()] == ["valid"]
