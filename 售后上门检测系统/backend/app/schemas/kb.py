"""知识库相关模型:文档入库与检索。"""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class DocumentIngestRequest(BaseModel):
    title: str = Field(min_length=1, max_length=255)
    doc_type: str = Field(default="manual", pattern=r"^(manual|fault_code_table|case)$")
    content: str = Field(min_length=1, description="文档正文文本(PDF/Word 解析为后续迭代)")
    brand: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=64)


class DocumentOut(BaseModel):
    id: int
    title: str
    doc_type: str
    status: str
    chunk_count: int
    brand: str | None = None
    model: str | None = None
    created_at: datetime | None = None

    model_config = {"from_attributes": True}


class ChunkOut(BaseModel):
    id: int
    chunk_index: int
    content: str
    meta: dict | None = None

    model_config = {"from_attributes": True}


class DocumentDetailOut(DocumentOut):
    chunks: list[ChunkOut] = []


class SearchRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    fault_code: str | None = Field(default=None, max_length=32)
    brand: str | None = Field(default=None, max_length=64)
    model: str | None = Field(default=None, max_length=64)
    top_k: int | None = Field(default=None, ge=1, le=20)


class SearchHitOut(BaseModel):
    doc_id: int
    doc_title: str
    chunk_index: int
    content: str
    score: float
    metadata: dict | None = None


class SearchResponse(BaseModel):
    query: str
    hits: list[SearchHitOut]
