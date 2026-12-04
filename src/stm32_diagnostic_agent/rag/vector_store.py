"""本地 Chroma 索引管理及原生向量查询适配。"""

import hashlib
import json
import logging
from collections.abc import Sequence

import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from stm32_diagnostic_agent.rag.embeddings import EmbeddingError, validate_vectors
from stm32_diagnostic_agent.rag.settings import ChromaSettings, EmbeddingProfile

logger = logging.getLogger(__name__)


class VectorStoreError(RuntimeError):
    """存储或输入错误；code 区分 storage、invalid_input 与 incompatible。"""

    def __init__(self, message: str, *, code: str = "storage") -> None:
        """构造安全错误消息和分类码，不保存底层异常正文。"""
        super().__init__(message)
        self.code = code


def _json(value: object) -> str:
    """返回稳定、无 NaN 的 JSON 文本，用于配置及完整 Metadata 的无损存储。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


class ChromaIndex:
    """一个 Collection 的单写入者索引管理器；打开时校验模型身份及已存向量维度。

    完整 Metadata 序列化为 JSON 保留 None、列表与嵌套字段。原生 Chroma upsert
    接收已经准备好的向量，避免 LangChain 再次向量化；生命周期及读取使用其集成组件。
    """

    def __init__(
        self, settings: ChromaSettings, embeddings: Embeddings, profile: EmbeddingProfile,
        *, expected_dimension: int | None = None, create_if_missing: bool = True,
    ) -> None:
        """打开本地 Collection；默认允许创建，查询入口可要求已有库。此处不调用模型。"""
        self.settings = settings
        self.embeddings = embeddings
        self.expected_dimension = expected_dimension
        self._profile = profile.identity()
        self._dimension = None
        try:
            path = settings.persist_directory.resolve()
            if not create_if_missing and not (path / "chroma.sqlite3").is_file():
                raise VectorStoreError("找不到本地 Chroma 数据库，请先建库", code="not_found")
            self._client = chromadb.PersistentClient(
                path=str(path), settings=Settings(anonymized_telemetry=False),
            )
            try:
                collection = self._client.get_collection(settings.collection_name, embedding_function=None)
            except NotFoundError:
                if not create_if_missing:
                    raise VectorStoreError("找不到指定 Collection，请检查配置或先建库", code="not_found") from None
                collection = None
            if collection is not None:
                metadata = collection.metadata or {}
                if "index_config" not in metadata:
                    raise VectorStoreError("已有 Collection 缺少索引配置，请使用独立的新 Collection", code="incompatible")
                saved = json.loads(metadata["index_config"])
                if saved.get("schema_version") != 1 or saved.get("embedding") != self._profile:
                    raise VectorStoreError("Embedding 模型、地址或索引版本不兼容，请更换 Collection", code="incompatible")
                self._dimension = saved.get("dimension")
                if expected_dimension is not None and self._dimension is not None and expected_dimension != self._dimension:
                    raise VectorStoreError("配置的 Embedding 维度与已有索引不兼容", code="incompatible")
                if collection.count():
                    sample = collection.get(limit=1, include=["embeddings"])["embeddings"]
                    if self._dimension is None or len(sample[0]) != self._dimension:
                        raise VectorStoreError("已有向量与索引维度记录不一致", code="incompatible")
            self._store = Chroma(
                client=self._client, collection_name=settings.collection_name, embedding_function=None,
                collection_metadata={"index_config": _json(self._config())},
                create_collection_if_not_exists=collection is None,
            )
            self._collection = self._client.get_collection(settings.collection_name, embedding_function=None)
        except VectorStoreError:
            raise
        except Exception:
            logger.error("Chroma 打开失败（storage）")
            raise VectorStoreError("Chroma 打开失败，请检查路径、权限和数据库状态") from None

    def _config(self) -> dict:
        """返回不含凭据的索引配置，包括已发现维度；创建空索引时维度为 None。"""
        return {"schema_version": 1, "embedding": self._profile, "dimension": self._dimension}

    def _read(self) -> dict[str, dict]:
        """读取管理记录及向量供同步和复用；底层失败转为安全的存储异常。"""
        try:
            result = self._store.get(include=["documents", "metadatas", "embeddings"])
            return {
                record_id: {"text": text, "metadata": metadata, "vector": list(map(float, vector))}
                for record_id, text, metadata, vector in zip(
                    result["ids"], result["documents"], result["metadatas"], result["embeddings"], strict=True,
                )
            }
        except Exception:
            logger.error("Chroma 读取失败（storage）")
            raise VectorStoreError("Chroma 读取失败，请检查数据库状态") from None

    def count(self) -> int:
        """返回当前记录数量，不调用 Embedding 模型。"""
        try:
            return self._collection.count()
        except Exception:
            raise VectorStoreError("Chroma 统计记录失败") from None

    def filter_chunk_ids(self, conditions: dict[str, str]) -> list[str]:
        """按标量等值条件取候选 ID，只读取 Metadata；多个条件取交集。"""
        try:
            # source 已独立保存，可用原生过滤缩小旧库 JSON 扫描范围。
            source = conditions.get("source")
            result = self._store.get(
                where={"source": source} if source is not None else None, include=["metadatas"],
            )
            ids = []
            for key, metadata in zip(result["ids"], result["metadatas"], strict=True):
                original = json.loads(metadata["metadata_json"])
                if all(original.get(field) == value for field, value in conditions.items()):
                    ids.append(key)
            return ids
        except Exception:
            raise VectorStoreError("Chroma 读取过滤 Metadata 失败") from None

    def query_vector(
        self, vector: list[float], *, top_k: int, ids: list[str] | None = None,
    ) -> list[tuple[Document, float]]:
        """在候选 ID 范围内查询向量，返回原文 Document 和平方 L2 距离。"""
        if ids == []:
            return []
        validate_vectors([vector], 1, self._dimension)
        try:
            config = self._collection.configuration
            if (config.get("hnsw") or {}).get("space") != "l2":
                raise VectorStoreError("检索仅支持平方 L2 距离的 HNSW Collection", code="incompatible")
            result = self._collection.query(
                query_embeddings=[vector], ids=ids, n_results=top_k,
                include=["documents", "metadatas", "distances"],
            )
            return [
                (Document(id=key, page_content=body, metadata=json.loads(metadata["metadata_json"])), float(distance))
                for key, body, metadata, distance in zip(
                    result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0], strict=True,
                )
            ]
        except VectorStoreError:
            raise
        except Exception:
            raise VectorStoreError("Chroma 向量查询或结果读取失败") from None

    def info(self) -> dict:
        """返回安全配置、实际维度、记录数及本地路径，不包含密钥。"""
        return {
            **self._config(), "count": self.count(), "collection": self.settings.collection_name,
            "persist_directory": str(self.settings.persist_directory.resolve()),
        }

    def get_documents(self) -> list[Document]:
        """按 ID 返回保存的原文和完整 Metadata，用于验证持久化；不执行检索。"""
        try:
            result = self._store.get(include=["documents", "metadatas"])
            documents = [
                Document(id=key, page_content=body, metadata=json.loads(metadata["metadata_json"]))
                for key, body, metadata in zip(
                    result["ids"], result["documents"], result["metadatas"], strict=True,
                )
            ]
            return sorted(documents, key=lambda document: document.id)
        except VectorStoreError:
            raise
        except Exception:
            raise VectorStoreError("索引 Metadata 无法恢复，请检查数据格式") from None

    def upsert_documents(self, chunks: Sequence[Document]) -> dict:
        """按块 ID 新增或更新输入记录，不删除其他块；正文相同则复用已存向量。"""
        return self._write(chunks, synchronize=False, sources=None)

    def sync_documents(self, chunks: Sequence[Document], *, sources: Sequence[str] | None = None) -> dict:
        """将指定范围同步为完整快照，写入成功后删除范围内旧块。

        sources=None 表示整个 Collection 是本次输入的完整知识快照，会清理已移除文件。
        指定 sources 表示这些来源的完整快照；空块列表可显式清空该范围，其他来源保留。
        """
        if isinstance(sources, str) or (sources is not None and any(not isinstance(source, str) or not source for source in sources)):
            raise VectorStoreError("sources 必须是来源字符串列表", code="invalid_input")
        return self._write(chunks, synchronize=True, sources=None if sources is None else set(sources))

    def _write(self, chunks: Sequence[Document], *, synchronize: bool, sources: set[str] | None) -> dict:
        """规划输入、准备全部新向量、批次 upsert，最后清理旧块；返回更新统计。

        Chroma 多批次操作不构成跨批事务。写失败时可能有新块，但删除阶段不会提前执行；
        重复执行同一快照会幂等收敛。此管理器不支持并发写入同一 Collection。
        """
        incoming = {}
        try:
            for chunk in chunks:
                if (not chunk.id or not chunk.page_content.strip()
                        or not isinstance(chunk.metadata.get("source"), str) or not chunk.metadata["source"]):
                    raise ValueError("缺少块 ID、正文或来源")
                if chunk.metadata.get("chunk_id", chunk.id) != chunk.id:
                    raise ValueError("块 ID 与 Metadata 不一致")
                if sources is not None and chunk.metadata["source"] not in sources:
                    raise ValueError("输入来源不在同步范围中")
                row = {"text": chunk.page_content, "metadata": {
                    "source": chunk.metadata["source"],
                    "content_sha256": hashlib.sha256(chunk.page_content.encode("utf-8")).hexdigest(),
                    "metadata_json": _json(chunk.metadata),
                }}
                if chunk.id in incoming and incoming[chunk.id] != row:
                    raise ValueError("重复 ID 对应不同内容")
                incoming[chunk.id] = row
        except (ValueError, TypeError, AttributeError):
            raise VectorStoreError("输入块或同步范围不合法，请检查 ID、来源及 JSON Metadata", code="invalid_input") from None
        existing = self._read()
        pending = {key: row for key, row in incoming.items()
                   if key not in existing or row["text"] != existing[key]["text"] or row["metadata"] != existing[key]["metadata"]}
        obsolete = [key for key, row in existing.items() if key not in incoming
                    and synchronize and (sources is None or row["metadata"]["source"] in sources)]
        cache = {hashlib.sha256(row["text"].encode("utf-8")).hexdigest(): row["vector"] for row in existing.values()}
        new_texts = {row["metadata"]["content_sha256"]: row["text"] for row in pending.values()
                     if row["metadata"]["content_sha256"] not in cache}
        if new_texts:
            try:
                vectors = self.embeddings.embed_documents(list(new_texts.values()))
            except EmbeddingError:
                raise
            except Exception:
                raise EmbeddingError("Embedding 批量调用失败，旧记录未删除", code="unexpected") from None
            dimension = validate_vectors(vectors, len(new_texts), self._dimension or self.expected_dimension)
            if self._dimension is None:
                try:
                    config = {**self._config(), "dimension": dimension}
                    self._collection.modify(metadata={"index_config": _json(config)})
                except Exception:
                    raise VectorStoreError("保存索引维度失败，旧记录未删除") from None
                self._dimension = dimension
            cache.update(zip(new_texts, vectors, strict=True))
        try:
            keys = list(pending)
            batch_size = min(128, self._client.get_max_batch_size())
            for start in range(0, len(keys), batch_size):
                batch = keys[start:start + batch_size]
                # 显式传递已准备向量，禁止 Chroma 隐式使用默认模型或重复调用 Embedding。
                self._collection.upsert(
                    ids=batch, documents=[pending[key]["text"] for key in batch],
                    metadatas=[pending[key]["metadata"] for key in batch],
                    embeddings=[cache[pending[key]["metadata"]["content_sha256"]] for key in batch],
                )
            if obsolete:
                self._store.delete(ids=obsolete)
        except Exception:
            logger.error("Chroma 同步失败（storage）")
            raise VectorStoreError("Chroma 同步失败，可能存在部分新记录；请修复存储后重试相同快照") from None
        return {
            "added": sum(key not in existing for key in pending),
            "updated": sum(key in existing for key in pending),
            "unchanged": len(incoming) - len(pending), "deleted": len(obsolete),
            "embedded_texts": len(new_texts), "reused_vectors": sum(
                row["metadata"]["content_sha256"] not in new_texts for row in pending.values()
            ), "count": self.count(), "dimension": self._dimension,
        }

    def delete_documents(self, ids: Sequence[str]) -> int:
        """幂等删除指定 ID，返回实际存在并删除的数量；不调用 Embedding。"""
        if isinstance(ids, str) or any(not isinstance(key, str) or not key for key in ids):
            raise VectorStoreError("ids 必须是非空 ID 字符串的列表", code="invalid_input")
        present = set(ids).intersection(self._read())
        if present:
            try:
                self._store.delete(ids=sorted(present))
            except Exception:
                raise VectorStoreError("Chroma 删除记录失败，请检查存储后重试") from None
        return len(present)

    def delete_source(self, source: str) -> int:
        """按来源删除该文件的全部块，返回删除数量；仅用于索引管理，不提供过滤检索。"""
        return self.delete_documents([key for key, row in self._read().items() if row["metadata"]["source"] == source])
