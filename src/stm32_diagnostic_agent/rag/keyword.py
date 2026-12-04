"""基于现有 Chroma 文本快照的 BM25+ 关键词索引。"""

import re
from collections.abc import Mapping

from rank_bm25 import BM25Plus

from stm32_diagnostic_agent.rag.retrieval import RetrievalResult, validate_search
from stm32_diagnostic_agent.rag.vector_store import ChromaIndex

_HAN = r"\u3400-\u4dbf\u4e00-\u9fff\U00020000-\U000323af"
_PARTS = re.compile(rf"[{_HAN}]+|[a-zA-Z0-9_]+(?:[-.][a-zA-Z0-9_]+)*")


def tokenize(text: str) -> list[str]:
    """保留大小写无关的完整代码词，对连续汉字生成相邻二元组及单字。"""
    tokens = []
    for part in _PARTS.findall(text):
        if part.isascii():
            tokens.append(part.lower())
        else:
            tokens.extend(part)
            tokens.extend(part[index:index + 2] for index in range(len(part) - 1))
    return tokens


class BM25Retriever:
    """在内存维护关键词索引，持久化数据以 Chroma 为准。"""

    def __init__(self, index: ChromaIndex) -> None:
        """接收已打开的 Chroma 索引，首次查询或 reload 时建立词频索引。"""
        self.index = index
        self._documents = []
        self._model = None

    def reload(self) -> int:
        """读取当前块快照，正文或 ID 发生变化时重算词频，并刷新 Metadata。"""
        documents = self.index.get_documents()
        if [(doc.id, doc.page_content) for doc in documents] != [
            (doc.id, doc.page_content) for doc in self._documents
        ]:
            corpus = [tokenize(doc.page_content) for doc in documents]
            self._model = BM25Plus(corpus) if any(corpus) else None
        self._documents = documents
        return len(documents)

    def search(
        self, query: str, *, top_k: int = 5, metadata_filter: Mapping[str, str] | None = None,
    ) -> list[RetrievalResult]:
        """在满足等值条件且有词项命中的块中，按原始 BM25+ 分数降序取 Top K。"""
        validate_search(query, top_k, metadata_filter)
        terms = list(dict.fromkeys(tokenize(query)))
        self.reload()
        if not terms or self._model is None:
            return []
        conditions = metadata_filter or {}
        candidates = [
            index for index, document in enumerate(self._documents)
            if all(document.metadata.get(key) == value for key, value in conditions.items())
            # BM25+ 的 delta 可让无词项匹配的文档得到常数分。
            and any(term in self._model.doc_freqs[index] for term in terms)
        ]
        if not candidates:
            return []
        scores = self._model.get_batch_scores(terms, candidates)
        ranking = sorted(zip(candidates, scores, strict=True), key=lambda pair: (-pair[1], pair[0]))
        return [
            RetrievalResult(
                chunk_id=self._documents[index].id, text=self._documents[index].page_content,
                metadata=self._documents[index].metadata, score=float(score), score_type="bm25_plus",
            )
            for index, score in ranking[:top_k]
        ]
