"""离线验证文档加载、原文切分、Metadata、稳定 ID 及异常；PDF 均为临时合成样本。"""

import shutil

import pytest
from pydantic import ValidationError
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from stm32_diagnostic_agent.rag import ChunkingConfig, DocumentChunker, DocumentLoadError, KnowledgeLoader
from stm32_diagnostic_agent.rag.inspect import main


def write_text(root, name, content):
    """在临时目录写入 UTF-8 测试文本，返回路径；不访问项目知识文件。"""
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


def make_pdf(path, pages, password=None):
    """生成含指定 ASCII 文本或空白页的临时 PDF，可选加密；不用于版式交付。"""
    writer = PdfWriter()
    for text in pages:
        page = writer.add_blank_page(width=400, height=400)
        if text is not None:
            font = DictionaryObject({
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            })
            page[NameObject("/Resources")] = DictionaryObject({
                NameObject("/Font"): DictionaryObject({NameObject("/F1"): font}),
            })
            stream = DecodedStreamObject()
            stream.set_data(f"BT /F1 12 Tf 50 300 Td ({text}) Tj ET".encode("ascii"))
            page[NameObject("/Contents")] = writer._add_object(stream)
    if password:
        writer.encrypt(password)
    with path.open("wb") as output:
        writer.write(output)


@pytest.mark.parametrize(("extension", "file_type"), [("txt", "txt"), ("md", "markdown"), ("markdown", "markdown"), ("c", "c"), ("h", "h"), ("MD", "markdown")])
def test_text_types_and_unknown_chip(tmp_path, extension, file_type):
    """验证支持的文本类型保留原文，不根据文件名或正文中的芯片字符串猜测型号。"""
    name = f"STM32G070.{extension}"
    text = "# 模拟资料\n  STM32F103 是正文测试字符串，不构成型号映射。\n"
    write_text(tmp_path, name, text)
    document = KnowledgeLoader(tmp_path).load_file(name)[0]
    assert document.page_content == text
    assert document.metadata["source"] == name
    assert document.metadata["file_type"] == file_type
    assert document.metadata["chip_model"] is None
    assert document.metadata["chip_model_source"] == "unknown"
    assert document.metadata["page"] is None


def test_explicit_chip_and_source_mapping(tmp_path):
    """验证相对来源映射优先于统一配置，未知项不作自动推断。"""
    write_text(tmp_path, "sub/example.txt", "模拟资料")
    loader = KnowledgeLoader(tmp_path, chip_model="EXPLICIT-SIMULATED", chip_models={"sub/example.txt": "MAPPED-SIMULATED"})
    metadata = loader.load_file("sub/example.txt")[0].metadata
    assert metadata["chip_model"] == "MAPPED-SIMULATED"
    assert metadata["chip_model_source"] == "mapping"
    metadata = KnowledgeLoader(tmp_path, chip_model="EXPLICIT-SIMULATED").load_file("sub/example.txt")[0].metadata
    assert metadata["chip_model"] == "EXPLICIT-SIMULATED"
    assert metadata["chip_model_source"] == "explicit"


@pytest.mark.parametrize("options", [{"chip_model": " "}, {"chip_models": {"x.txt": ""}}])
def test_empty_chip_configuration(tmp_path, options):
    """拒绝空字符串型号配置，未知状态应使用 None。"""
    with pytest.raises(ValueError):
        KnowledgeLoader(tmp_path, **options)


def test_bom_and_newline_normalization(tmp_path):
    """验证兼容 UTF-8 BOM，且明确采用 LF 换行规范。"""
    (tmp_path / "a.txt").write_bytes(b"\xef\xbb\xbfA\r\nB\r\n")
    assert KnowledgeLoader(tmp_path).load_file("a.txt")[0].page_content == "A\nB\n"


def test_pdf_pages_and_chunk_metadata(tmp_path):
    """加载两页合成 PDF，验证实际物理页码、内容及每文件连续块序号。"""
    make_pdf(tmp_path / "sample.pdf", ["SIMULATED PAGE ONE", "SIMULATED PAGE TWO"])
    documents = KnowledgeLoader(tmp_path).load_file("sample.pdf")
    assert [doc.metadata["page"] for doc in documents] == [1, 2]
    assert "PAGE ONE" in documents[0].page_content
    chunks = DocumentChunker(ChunkingConfig(chunk_size=12, chunk_overlap=3)).split_documents(documents)
    assert {chunk.metadata["page"] for chunk in chunks} == {1, 2}
    assert [chunk.metadata["chunk_index"] for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.metadata["section_title"] is None and chunk.metadata["start_line"] is None for chunk in chunks)


def test_blank_pdf_page_does_not_renumber(tmp_path):
    """验证空白页不输出文本，但后续页面仍保留原始物理页号。"""
    make_pdf(tmp_path / "mixed.pdf", [None, "SIMULATED SECOND PAGE"])
    documents = KnowledgeLoader(tmp_path).load_file("mixed.pdf")
    assert len(documents) == 1
    assert documents[0].metadata["page"] == 2


def test_markdown_headers_fences_and_original_text(tmp_path):
    """验证 ATX、Setext、标题层级、围栏伪标题，以及正文空格与缩进均保留。"""
    text = "前言\n\n# 模拟标题\n\n## 模拟章节\n保留两个空格。  \n\n```c\n# not_a_heading\n    code;\n```\n\n子标题\n------\n正文\n"
    write_text(tmp_path, "example.md", text)
    documents = KnowledgeLoader(tmp_path).load_file("example.md")
    chunks = DocumentChunker(ChunkingConfig(chunk_size=500, chunk_overlap=20)).split_documents(documents)
    assert "".join(chunk.page_content for chunk in chunks) == text
    assert chunks[0].metadata["section_title"] is None
    assert "not_a_heading" not in [chunk.metadata["section_title"] for chunk in chunks]
    assert chunks[-1].metadata["section_path"] == ["模拟标题", "子标题"]
    assert any("    code;" in chunk.page_content for chunk in chunks)
    assert any("保留两个空格。  \n" in chunk.page_content for chunk in chunks)


@pytest.mark.parametrize("extension", ["c", "h"])
def test_code_line_numbers_and_preserved_indentation(tmp_path, extension):
    """使用仅供切分的代码字符串，验证字符区间和包含式代码行号能回到原文。"""
    text = "/* SIMULATED TEXT ONLY */\n#define MOCK_FLAG 1\n\nint mock_value(void) {\n    return MOCK_FLAG;\n}\n"
    write_text(tmp_path, f"example.{extension}", text)
    docs = KnowledgeLoader(tmp_path).load_file(f"example.{extension}")
    chunks = DocumentChunker(ChunkingConfig(chunk_size=38, chunk_overlap=8)).split_documents(docs)
    for chunk in chunks:
        meta = chunk.metadata
        start, end = meta["char_start"], meta["char_end"]
        assert chunk.page_content == text[start:end]
        assert meta["start_line"] == text[:start].count("\n") + 1
        assert meta["end_line"] == text[:end - 1].count("\n") + 1
        assert meta["section_title"] is None
    assert any("    return" in chunk.page_content for chunk in chunks)


def test_chunk_size_exact_overlap_and_metadata(tmp_path):
    """使用没有语义分隔符的文本验证精确字符重叠、大小及完整位置 Metadata。"""
    text = "abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    write_text(tmp_path, "a.txt", text)
    documents = KnowledgeLoader(tmp_path).load_file("a.txt")
    chunks = DocumentChunker(ChunkingConfig(chunk_size=20, chunk_overlap=5)).split_documents(documents)
    assert all(len(chunk.page_content) <= 20 for chunk in chunks)
    for left, right in zip(chunks, chunks[1:]):
        assert left.page_content[-5:] == right.page_content[:5]
        assert left.metadata["char_end"] - right.metadata["char_start"] == 5
    assert documents[0].metadata.get("chunk_index") is None
    for index, chunk in enumerate(chunks):
        assert chunk.id == chunk.metadata["chunk_id"]
        assert len(chunk.id) == 64
        assert chunk.metadata["chunk_index"] == index
        assert chunk.metadata["chip_model"] is None


def test_zero_overlap_and_original_coverage(tmp_path):
    """验证零重叠时原文可由块顺序拼接还原，无内容改写。"""
    text = "模拟测试文本。" * 20
    write_text(tmp_path, "a.txt", text)
    chunks = DocumentChunker(ChunkingConfig(chunk_size=25, chunk_overlap=0)).split_documents(KnowledgeLoader(tmp_path).load_file("a.txt"))
    assert "".join(chunk.page_content for chunk in chunks) == text


@pytest.mark.parametrize("text", ["A" * 180, "相同段落\n" * 30])
def test_repeated_text_still_has_unique_position_ids(tmp_path, text):
    """验证重复内容块不会仅因正文相同而被误合并，位置 ID 仍唯一。"""
    write_text(tmp_path, "repeat.txt", text)
    chunks = DocumentChunker(ChunkingConfig(chunk_size=20, chunk_overlap=5)).split_documents(KnowledgeLoader(tmp_path).load_file("repeat.txt"))
    assert len({chunk.id for chunk in chunks}) == len(chunks)
    for chunk in chunks:
        assert text[chunk.metadata["char_start"]:chunk.metadata["char_end"]] == chunk.page_content


def test_ids_stable_reloaded_relocated_and_deduplicated(tmp_path):
    """验证重复运行、重复原文单元及根目录迁移均不制造新 ID。"""
    root = tmp_path / "first"
    write_text(root, "a.txt", "重复加载的模拟资料。" * 20)
    config = ChunkingConfig(chunk_size=40, chunk_overlap=5)
    loader = KnowledgeLoader(root)
    chunker = DocumentChunker(config)
    first = chunker.split_documents(loader.load_file("a.txt"))
    second = chunker.split_documents(loader.load_file("a.txt"))
    doubled = chunker.split_documents(loader.load_file("a.txt") + loader.load_file("a.txt"))
    ids = [chunk.id for chunk in first]
    assert ids == [chunk.id for chunk in second] == [chunk.id for chunk in doubled]
    relocated = tmp_path / "second"
    shutil.copytree(root, relocated)
    assert ids == [chunk.id for chunk in chunker.split_documents(KnowledgeLoader(relocated).load_file("a.txt"))]


def test_identity_changes_for_content_source_configuration_or_chip(tmp_path):
    """验证不同来源、内容、切分配置及显式芯片 Metadata 不错误复用 ID。"""
    write_text(tmp_path, "a.txt", "模拟资料的文本内容。" * 10)
    write_text(tmp_path, "b.txt", "模拟资料的文本内容。" * 10)
    loader = KnowledgeLoader(tmp_path)
    chunker = DocumentChunker(ChunkingConfig(chunk_size=40, chunk_overlap=5))
    base = {chunk.id for chunk in chunker.split_documents(loader.load_file("a.txt"))}
    alternatives = [
        chunker.split_documents(loader.load_file("b.txt")),
        DocumentChunker(ChunkingConfig(chunk_size=41, chunk_overlap=5)).split_documents(loader.load_file("a.txt")),
        chunker.split_documents(KnowledgeLoader(tmp_path, chip_model="SIMULATED").load_file("a.txt")),
    ]
    write_text(tmp_path, "a.txt", "更新后的模拟资料。" * 10)
    alternatives.append(chunker.split_documents(loader.load_file("a.txt")))
    assert all(base.isdisjoint({chunk.id for chunk in chunks}) for chunks in alternatives)


@pytest.mark.parametrize(("name", "data", "expected"), [
    ("missing.txt", None, "not_found"), ("empty.txt", b"", "empty"),
    ("blank.txt", b"  \n", "no_text"), ("bad.txt", b"\xff\xff", "parse_error"),
    ("bad.pdf", b"not a pdf", "parse_error"), ("unsupported.csv", b"a,b", "unsupported"),
])
def test_file_errors(tmp_path, name, data, expected):
    """验证文件缺失、空白、编码损坏、PDF 损坏及不支持后缀均明确报错。"""
    if data is not None:
        (tmp_path / name).write_bytes(data)
    with pytest.raises(DocumentLoadError) as caught:
        KnowledgeLoader(tmp_path).load_file(name)
    assert caught.value.code == expected
    assert caught.value.source == name


@pytest.mark.parametrize("kind", ["blank", "encrypted"])
def test_pdf_unextractable_errors(tmp_path, kind):
    """验证空白 PDF 和未提供密码的加密 PDF 不返回伪造正文。"""
    make_pdf(tmp_path / "a.pdf", [None] if kind == "blank" else ["SIMULATED"], password="test-only" if kind == "encrypted" else None)
    with pytest.raises(DocumentLoadError) as caught:
        KnowledgeLoader(tmp_path).load_file("a.pdf")
    assert caught.value.code == ("no_text" if kind == "blank" else "parse_error")


def test_directory_sort_filter_and_fail_fast(tmp_path):
    """验证递归排序、支持后缀筛选及目录中损坏文档不会被静默跳过。"""
    write_text(tmp_path, "z.txt", "模拟 Z")
    write_text(tmp_path, "sub/a.md", "# 模拟 A\n正文")
    write_text(tmp_path, "notes.json", "{}")
    loader = KnowledgeLoader(tmp_path)
    assert [doc.metadata["source"] for doc in loader.load_directory()] == ["sub/a.md", "z.txt"]
    assert [doc.metadata["source"] for doc in loader.load()] == ["sub/a.md", "z.txt"]
    (tmp_path / "bad.pdf").write_bytes(b"bad pdf")
    with pytest.raises(DocumentLoadError):
        loader.load_directory()


def test_missing_empty_outside_and_nonfile_paths(tmp_path):
    """验证目录缺失、空目录、越界路径及目录当文件时均明确报错。"""
    with pytest.raises(DocumentLoadError) as caught:
        KnowledgeLoader(tmp_path / "missing").load_directory()
    assert caught.value.code == "not_directory"
    with pytest.raises(DocumentLoadError) as caught:
        KnowledgeLoader(tmp_path).load_directory()
    assert caught.value.code == "empty_directory"
    with pytest.raises(DocumentLoadError) as caught:
        KnowledgeLoader(tmp_path).load_file("../outside.txt")
    assert caught.value.code == "outside_root"
    with pytest.raises(DocumentLoadError) as caught:
        KnowledgeLoader(tmp_path).load_file(tmp_path)
    assert caught.value.code == "not_file"


@pytest.mark.parametrize("config", [
    {"chunk_size": 0}, {"chunk_size": -1}, {"chunk_overlap": -1},
    {"chunk_size": 10, "chunk_overlap": 10}, {"chunk_size": 10, "chunk_overlap": 11},
    {"chunk_size": 2.5}, {"chunk_size": True},
])
def test_invalid_chunk_settings(config):
    """验证大小、重叠边界及非整数输入在处理前被拒绝。"""
    with pytest.raises(ValidationError):
        ChunkingConfig(**config)


def test_cli_success_and_error(tmp_path, capsys):
    """验证离线命令展示内容及 Metadata，非法配置和文件错误返回非零状态。"""
    write_text(tmp_path, "a.txt", "模拟资料")
    args = ["--knowledge-dir", str(tmp_path), "--file", "a.txt", "--chunk-size", "30", "--chunk-overlap", "5"]
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "文本块数量：1" in output
    assert '"chip_model": null' in output
    assert "模拟资料" in output
    assert main(["--knowledge-dir", str(tmp_path), "--file", "missing.txt"]) == 1
    assert "不存在" in capsys.readouterr().out
    assert main(["--chunk-size", "10", "--chunk-overlap", "10"]) == 1
