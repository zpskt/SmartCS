from __future__ import annotations

from app.models.conversation import Conversation, Message
from app.repositories.base import BaseRepository


class ConversationRepository(BaseRepository[Conversation]):
    model = Conversation

    def create(self, *, user_id: int, diagnosis_id: int | None = None, status: str = "active") -> Conversation:
        conv = Conversation(user_id=user_id, diagnosis_id=diagnosis_id, status=status)
        self.add(conv)
        self.flush()
        return conv

    def get_owned(self, conversation_id: int, user_id: int) -> Conversation | None:
        return (
            self.session.query(Conversation)
            .filter(Conversation.id == conversation_id, Conversation.user_id == user_id)
            .one_or_none()
        )

    def list_by_user(self, user_id: int, *, page: int = 1, page_size: int = 20) -> tuple[list[Conversation], int]:
        query = self.session.query(Conversation).filter(Conversation.user_id == user_id).order_by(Conversation.id.desc())
        total = query.count()
        items = query.offset((page - 1) * page_size).limit(page_size).all()
        return items, total

    def add_message(self, conversation_id: int, *, role: str, content: str, meta: dict | None = None) -> Message:
        msg = Message(conversation_id=conversation_id, role=role, content=content, meta=meta)
        self.add(msg)
        self.flush()
        return msg

    def list_messages(self, conversation_id: int) -> list[Message]:
        return (
            self.session.query(Message)
            .filter(Message.conversation_id == conversation_id)
            .order_by(Message.id.asc())
            .all()
        )

    def touch(self, conversation: Conversation) -> None:
        conversation.updated_at = conversation.updated_at  # 触发 onupdate
        self.flush()
