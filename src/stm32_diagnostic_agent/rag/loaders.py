"""按类型加载本地知识文档为 LangChain Document，记录来源、摘要和显式芯片信息。"""

import hashlib
from collections.abc import Iterator, Mapping
from io import BytesIO
from pathlib import Path

from langchain_core.document_loaders import BaseLoader
from langchain_core.documents import Document
from pypdf import PdfReader

FILE_TYPES = {".pdf": "pdf", ".md": "markdown", ".markdown": "markdown", ".txt": "txt", ".c": "c", ".h": "h"}


class DocumentLoadError(RuntimeError):
    """文档无法加载；code 提供错误分类，source 提供出错文件来源。"""

    def __init__(self, source: str, code: str, message: str) -> None:
        """接收来源、分类和说明，构造可定位的文档错误；无返回值。"""
        super().__init__(f"{source}：{message}")
        self.source = source
        self.code = code


class KnowledgeLoader(BaseLoader):
    """加载指定知识根目录中的文件；不从文件名或正文猜测芯片型号。"""

    def __init__(
        self,
        knowledge_dir: str | Path = "data/knowledge",
        *,
        chip_model: str | None = None,
        chip_models: Mapping[str, str] | None = None,
    ) -> None:
        """设置根目录和芯片信息；相对来源映射优先于统一配置，未指定时为 None。

        chip_models 的键为根目录相对 POSIX 路径，值由调用方提供可靠的文档映射。
        这里只检验配置非空，不宣称已核实供应商资料；不会自动识别芯片。
        """
        self.root = Path(knowledge_dir).resolve()
        self.chip_models = dict(chip_models or {})
        if chip_model is not None and not chip_model.strip():
            raise ValueError("显式芯片型号不能为空")
        if any(not value.strip() for value in self.chip_models.values()):
            raise ValueError("文档芯片映射值不能为空")
        self.chip_model = chip_model

    def load_file(self, path: str | Path) -> list[Document]:
        """加载根目录内单个文件；相对路径以知识根目录为基准，PDF 按物理页返回。

        文本采用 UTF-8（兼容 BOM），换行规范为 LF，不摘要、不改写。
        缺失、不支持、空白、无法解析或越界文件抛出带 code 的 DocumentLoadError。
        """
        path = Path(path)
        path = (self.root / path).resolve() if not path.is_absolute() else path.resolve()
        try:
            source = path.relative_to(self.root).as_posix()
        except ValueError:
            raise DocumentLoadError(str(path), "outside_root", "文件必须位于知识根目录内") from None
        if not path.exists():
            raise DocumentLoadError(source, "not_found", "文件不存在")
        if not path.is_file():
            raise DocumentLoadError(source, "not_file", "路径不是普通文件")
        extension = path.suffix.lower()
        if extension not in FILE_TYPES:
            raise DocumentLoadError(source, "unsupported", "不支持的文件格式")
        try:
            data = path.read_bytes()
            if not data:
                raise DocumentLoadError(source, "empty", "文件为空")
            digest = hashlib.sha256(data).hexdigest()
            if extension == ".pdf":
                reader = PdfReader(BytesIO(data))
                documents = [Document(
                    page_content=page.extract_text(extraction_mode="plain") or "",
                    metadata={"page": index + 1, "total_pages": len(reader.pages)},
                ) for index, page in enumerate(reader.pages)]
            else:
                text = data.decode("utf-8-sig").replace("\r\n", "\n").replace("\r", "\n")
                documents = [Document(page_content=text)]
        except DocumentLoadError:
            raise
        except Exception as error:
            # 保留异常链供本地调试；命令行只显示带来源的说明，不输出原始文件内容。
            raise DocumentLoadError(source, "parse_error", "文件读取或解析失败，请检查格式、编码或加密状态") from error
        documents = [document for document in documents if document.page_content.strip()]
        if not documents:
            raise DocumentLoadError(source, "no_text", "没有可提取文本；空白或扫描 PDF 需要另行处理，本步不支持 OCR")
        chip = self.chip_models.get(source, self.chip_model)
        chip_source = "mapping" if source in self.chip_models else ("explicit" if chip is not None else "unknown")
        for document in documents:
            document.metadata = {
                **document.metadata,
                "source": source,
                "file_type": FILE_TYPES[extension],
                "document_sha256": digest,
                "chip_model": chip,
                "chip_model_source": chip_source,
                "page": document.metadata.get("page"),
            }
        return documents

    def load_directory(self) -> list[Document]:
        """递归按路径排序加载支持的文件；其他后缀不作为文档，任一文档失败即报错。

        返回全量原文单元列表；目录缺失或没有支持文件时明确报错，不返回静默空结果。
        """
        if not self.root.is_dir():
            raise DocumentLoadError(str(self.root), "not_directory", "知识目录不存在或不是目录")
        paths = sorted({path.resolve() for path in self.root.rglob("*") if path.is_file() and path.suffix.lower() in FILE_TYPES})
        if not paths:
            raise DocumentLoadError(str(self.root), "empty_directory", "目录中没有支持的知识文档")
        return [document for path in paths for document in self.load_file(path)]

    def lazy_load(self) -> Iterator[Document]:
        """提供 LangChain BaseLoader 标准迭代接口；逐个产出目录加载的原文单元。"""
        yield from self.load_directory()
