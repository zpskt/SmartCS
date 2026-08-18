"""RAG 服务:文档入库(分块→向量化→写库)与混合检索。

设计:
- 入库:KBChunk 落业务库获得稳定 ID,向量记录 id 采用 "chunk:{id}",payload 携带
  doc_id/brand/model/doc_type 等元数据,便于过滤与删除;
- 检索:向量语义检索 + 故障码精确匹配(故障码表命中优先置顶)。
"""
from __future__ import annotations

import re
from logging import Logger

from app.core.config import Settings
from app.core.exceptions import NotFoundError
from app.core.logging import get_logger
from app.integrations.embedding import Embedder
from app.integrations.vector_store import VectorRecord, VectorStore
from app.models.knowledge import KBDocument
from app.repositories.knowledge_repo import KnowledgeRepository

logger = get_logger(__name__)


class RAGService:
    def __init__(
        self,
        settings: Settings,
        kb_repo: KnowledgeRepository,
        vector_store: VectorStore,
        embedder: Embedder,
    ) -> None:
        self._settings = settings
        self._kb = kb_repo
        self._store = vector_store
        self._embedder = embedder

    # ---------- 入库 ----------
    def _chunk_text(self, text: str) -> list[str]:
        """按段落 + 字符长度切块,带重叠,保证可确定性与可测试性。"""
        size = self._settings.kb_chunk_size
        overlap = self._settings.kb_chunk_overlap
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text or "") if p.strip()]
        chunks: list[str] = []
        current = ""
        for para in paragraphs:
            if current and len(current) + len(para) + 1 > size:
                chunks.append(current)
                tail = current[-overlap:] if overlap else ""
                current = (tail + "\n" if tail else "") + para
            else:
                current = current + ("\n" if current else "") + para
        if current:
            chunks.append(current)
        return chunks

    @staticmethod
    def _parse_fault_code_table(content: str) -> list[dict]:
        """解析故障码对照表文本,每行: CODE|描述|处理方案(竖线分隔)。"""
        rows: list[dict] = []
        for line in content.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p.strip() for p in line.split("|")]
            if not parts or not re.fullmatch(r"[A-Za-z0-9_-]{1,32}", parts[0]):
                continue
            rows.append(
                {
                    "code": parts[0].upper(),
                    "description": parts[1] if len(parts) > 1 else None,
                    "solution": parts[2] if len(parts) > 2 else None,
                }
            )
        return rows

    def ingest_document(
        self,
        *,
        title: str,
        doc_type: str,
        content: str,
        brand: str | None = None,
        model: str | None = None,
    ) -> KBDocument:
        doc = self._kb.create_document(title=title, doc_type=doc_type, status="processing", brand=brand, model=model)
        try:
            chunk_texts = self._chunk_text(content)
            chunk_objs = self._kb.add_chunks(
                doc.id,
                [
                    (idx, chunk, {"doc_id": doc.id, "doc_type": doc_type, "brand": brand, "model": model})
                    for idx, chunk in enumerate(chunk_texts)
                ],
            )
            vectors = self._embedder.embed(chunk_texts)
            records = [
                VectorRecord(
                    id=f"chunk:{obj.id}",
                    vector=vector,
                    payload={
                        "doc_id": obj.doc_id,
                        "chunk_index": obj.chunk_index,
                        "doc_type": doc_type,
                        "brand": brand,
                        "model": model,
                    },
                )
                for obj, vector in zip(chunk_objs, vectors)
            ]
            if records:
                self._store.upsert(records)
            # 故障码对照表额外写入故障码表,支持精确命中置顶
            if doc_type == "fault_code_table":
                for row in self._parse_fault_code_table(content):
                    self._kb.upsert_fault_code(
                        code=row["code"],
                        brand=brand,
                        model=model,
                        description=row["description"],
                        solution=row["solution"],
                        doc_id=doc.id,
                    )
            self._kb.set_document_status(doc, "ready", chunk_count=len(chunk_objs))
            logger.info("知识库文档入库完成: id=%s chunks=%s", doc.id, len(chunk_objs))
            return doc
        except Exception:
            self._kb.set_document_status(doc, "failed")
            logger.exception("知识库文档入库失败: id=%s", doc.id)
            raise

    def delete_document(self, doc_id: int) -> None:
        doc = self._kb.get_document(doc_id)
        if not doc:
            raise NotFoundError("文档不存在")
        chunks = self._kb.list_chunks_by_doc(doc_id)
        if chunks:
            self._store.delete_by_ids([f"chunk:{c.id}" for c in chunks])
        self._kb.delete_chunks_by_doc(doc_id)
        self._kb.delete_fault_codes_by_doc(doc_id)
        self._kb.delete_document(doc)
        logger.info("知识库文档已删除: id=%s", doc_id)

    # ---------- 检索 ----------
    def search(
        self,
        *,
        query: str,
        fault_code: str | None = None,
        brand: str | None = None,
        model: str | None = None,
        top_k: int | None = None,
    ) -> list[dict]:
        top_k = top_k or self._settings.kb_top_k
        vector = self._embedder.embed_one(query or fault_code or "")
        payload_filter: dict = {}
        if brand:
            payload_filter["brand"] = brand
        if model:
            payload_filter["model"] = model
        vector_hits = self._store.search(vector, top_k=top_k * 2, filter=payload_filter or None)

        hits: list[dict] = []
        seen: set[tuple[int, int]] = set()

        # 故障码精确匹配置顶(高优先级)
        if fault_code:
            fc = self._kb.get_fault_code(fault_code, brand=brand, model=model)
            if fc and (fc.solution or fc.description):
                content = fc.solution or fc.description
                hits.append(
                    {
                        "doc_id": fc.doc_id or 0,
                        "doc_title": f"故障码对照表 {fc.code}",
                        "chunk_index": -1,
                        "content": content,
                        "score": 1.0,
                        "metadata": {"fault_code": fc.code, "brand": fc.brand, "model": fc.model},
                    }
                )
                seen.add((fc.doc_id or 0, -1))

        for hit in vector_hits:
            doc_id = hit.payload.get("doc_id")
            chunk_index = hit.payload.get("chunk_index")
            if (doc_id, chunk_index) in seen:
                continue
            seen.add((doc_id, chunk_index))
            doc = self._kb.get_document(doc_id) if doc_id else None
            hits.append(
                {
                    "doc_id": doc_id,
                    "doc_title": doc.title if doc else "",
                    "chunk_index": chunk_index,
                    "content": hit.payload.get("content") or self._chunk_content(doc_id, chunk_index),
                    "score": round(hit.score, 4),
                    "metadata": hit.payload,
                }
            )
            if len(hits) >= top_k:
                break
        return hits

    def _chunk_content(self, doc_id: int, chunk_index: int) -> str:
        """按需回表取分块原文(向量库只存 payload 时兜底)。"""
        chunks = self._kb.list_chunks_by_doc(doc_id)
        for c in chunks:
            if c.chunk_index == chunk_index:
                return c.content
        return ""
