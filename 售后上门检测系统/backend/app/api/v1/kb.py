"""知识库接口:文档入库、查询、删除、检索。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_kb_repo, get_rag_service, require_admin
from app.core.exceptions import NotFoundError
from app.repositories.knowledge_repo import KnowledgeRepository
from app.schemas.common import ApiResponse, Page, ok
from app.schemas.kb import (
    ChunkOut,
    DocumentDetailOut,
    DocumentIngestRequest,
    DocumentOut,
    SearchRequest,
    SearchResponse,
)
from app.services.rag_service import RAGService

router = APIRouter(prefix="/kb", tags=["kb"])


@router.post("/documents", response_model=ApiResponse[DocumentOut])
def ingest_document(
    req: DocumentIngestRequest,
    admin=Depends(require_admin),
    service: RAGService = Depends(get_rag_service),
):
    doc = service.ingest_document(
        title=req.title,
        doc_type=req.doc_type,
        content=req.content,
        brand=req.brand,
        model=req.model,
    )
    return ok(DocumentOut.model_validate(doc), message="入库成功")


@router.get("/documents", response_model=ApiResponse[Page[DocumentOut]])
def list_documents(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    kb_repo: KnowledgeRepository = Depends(get_kb_repo),
):
    items, total = kb_repo.list_documents(page=page, page_size=page_size)
    return ok(Page(items=[DocumentOut.model_validate(d) for d in items], total=total, page=page, page_size=page_size))


@router.get("/documents/{doc_id}", response_model=ApiResponse[DocumentDetailOut])
def document_detail(doc_id: int, kb_repo: KnowledgeRepository = Depends(get_kb_repo)):
    doc = kb_repo.get_document(doc_id)
    if not doc:
        raise NotFoundError("文档不存在")
    chunks = kb_repo.list_chunks_by_doc(doc_id)
    detail = DocumentDetailOut(
        **DocumentOut.model_validate(doc).model_dump(),
        chunks=[ChunkOut.model_validate(c) for c in chunks],
    )
    return ok(detail)


@router.delete("/documents/{doc_id}", response_model=ApiResponse[None])
def delete_document(
    doc_id: int,
    admin=Depends(require_admin),
    service: RAGService = Depends(get_rag_service),
):
    service.delete_document(doc_id)
    return ok(None, message="删除成功")


@router.post("/search", response_model=ApiResponse[SearchResponse])
def search(
    req: SearchRequest,
    service: RAGService = Depends(get_rag_service),
):
    hits = service.search(
        query=req.query,
        fault_code=req.fault_code,
        brand=req.brand,
        model=req.model,
        top_k=req.top_k,
    )
    return ok(SearchResponse(query=req.query, hits=hits))
