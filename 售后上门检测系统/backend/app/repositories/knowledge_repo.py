from __future__ import annotations

from sqlalchemy import or_

from app.models.knowledge import FaultCode, KBDocument, KBChunk
from app.repositories.base import BaseRepository


class KnowledgeRepository(BaseRepository[KBDocument]):
    model = KBDocument

    # ---------- 文档 ----------
    def create_document(self, *, title: str, doc_type: str, status: str = "processing", brand: str | None = None, model: str | None = None) -> KBDocument:
        doc = KBDocument(title=title, doc_type=doc_type, status=status, brand=brand, model=model)
        self.add(doc)
        self.flush()
        return doc

    def get_document(self, doc_id: int) -> KBDocument | None:
        return self.session.get(KBDocument, doc_id)

    def list_documents(self, *, page: int = 1, page_size: int = 20) -> tuple[list[KBDocument], int]:
        query = self.session.query(KBDocument).order_by(KBDocument.id.desc())
        total = query.count()
        items = query.offset((page - 1) * page_size).limit(page_size).all()
        return items, total

    def set_document_status(self, doc: KBDocument, status: str, chunk_count: int | None = None) -> KBDocument:
        doc.status = status
        if chunk_count is not None:
            doc.chunk_count = chunk_count
        self.flush()
        return doc

    def delete_document(self, doc: KBDocument) -> None:
        self.session.delete(doc)
        self.session.flush()

    # ---------- 分块 ----------
    def add_chunks(self, doc_id: int, chunks: list[tuple[int, str, dict | None]]) -> list[KBChunk]:
        """批量写入分块,chunks 为 [(index, content, metadata), ...]。"""
        objs = [KBChunk(doc_id=doc_id, chunk_index=idx, content=content, meta=meta) for idx, content, meta in chunks]
        self.session.add_all(objs)
        self.flush()
        return objs

    def list_chunks_by_doc(self, doc_id: int) -> list[KBChunk]:
        return (
            self.session.query(KBChunk)
            .filter(KBChunk.doc_id == doc_id)
            .order_by(KBChunk.chunk_index.asc())
            .all()
        )

    def delete_chunks_by_doc(self, doc_id: int) -> None:
        self.session.query(KBChunk).filter(KBChunk.doc_id == doc_id).delete(synchronize_session=False)
        self.session.flush()

    def delete_fault_codes_by_doc(self, doc_id: int) -> None:
        self.session.query(FaultCode).filter(FaultCode.doc_id == doc_id).delete(synchronize_session=False)
        self.session.flush()

    # ---------- 故障码 ----------
    def get_fault_code(self, code: str, brand: str | None = None, model: str | None = None) -> FaultCode | None:
        query = self.session.query(FaultCode).filter(FaultCode.code == code)
        if brand:
            query = query.filter(or_(FaultCode.brand == brand, FaultCode.brand.is_(None)))
        if model:
            query = query.filter(or_(FaultCode.model == model, FaultCode.model.is_(None)))
        return query.order_by(FaultCode.id.desc()).first()

    def upsert_fault_code(self, *, code: str, brand: str | None, model: str | None, description: str | None, solution: str | None, doc_id: int | None) -> FaultCode:
        existing = (
            self.session.query(FaultCode)
            .filter(FaultCode.code == code, FaultCode.brand == brand, FaultCode.model == model)
            .one_or_none()
        )
        if existing:
            existing.description = description or existing.description
            existing.solution = solution or existing.solution
            existing.doc_id = doc_id or existing.doc_id
            self.flush()
            return existing
        fc = FaultCode(code=code, brand=brand, model=model, description=description, solution=solution, doc_id=doc_id)
        self.add(fc)
        self.flush()
        return fc
