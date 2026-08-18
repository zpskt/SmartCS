"""多轮对话接口(V1.1 基础实现)。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import get_conversation_service, get_current_user
from app.models.user import User
from app.schemas.common import ApiResponse, Page, ok
from app.schemas.conversation import (
    ConversationCreateRequest,
    ConversationDetailOut,
    ConversationOut,
    MessageOut,
    SendMessageRequest,
)
from app.services.conversation_service import ConversationService

router = APIRouter(prefix="/conversations", tags=["conversations"])


@router.post("", response_model=ApiResponse[ConversationOut])
def create_conversation(
    req: ConversationCreateRequest,
    user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
):
    conv = service.create(user, req.diagnosis_id)
    return ok(ConversationOut.model_validate(conv), message="会话创建成功")


@router.get("", response_model=ApiResponse[Page[ConversationOut]])
def list_conversations(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
):
    items, total = service.list(user, page=page, page_size=page_size)
    return ok(
        Page(
            items=[ConversationOut.model_validate(c) for c in items],
            total=total,
            page=page,
            page_size=page_size,
        )
    )


@router.get("/{conversation_id}", response_model=ApiResponse[ConversationDetailOut])
def conversation_detail(
    conversation_id: int,
    user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
):
    conv = service.get(user, conversation_id)
    messages = service.list_messages(conv)
    detail = ConversationDetailOut(
        **ConversationOut.model_validate(conv).model_dump(),
        messages=[MessageOut.model_validate(m) for m in messages],
    )
    return ok(detail)


@router.post("/{conversation_id}/messages", response_model=ApiResponse[MessageOut])
async def send_message(
    conversation_id: int,
    req: SendMessageRequest,
    user: User = Depends(get_current_user),
    service: ConversationService = Depends(get_conversation_service),
):
    message = await service.send_message(user, conversation_id, req.content)
    return ok(MessageOut.model_validate(message))
