"""多轮对话相关模型。"""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field


class ConversationCreateRequest(BaseModel):
    diagnosis_id: int | None = None


class MessageOut(BaseModel):
    id: int
    role: str
    content: str
    created_at: datetime | None = None

    model_config = {"from_attributes": True}


class ConversationOut(BaseModel):
    id: int
    status: str
    diagnosis_id: int | None = None
    created_at: datetime | None = None

    model_config = {"from_attributes": True}


class ConversationDetailOut(ConversationOut):
    messages: list[MessageOut] = []


class SendMessageRequest(BaseModel):
    content: str = Field(min_length=1, max_length=2000)
