"""对话服务:多轮对话(V1.1 能力,本期提供基础实现)。

流程:追加用户消息 → 复用诊断图生成回复 → 追加助手消息。
"""
from __future__ import annotations

import asyncio
import json
from logging import Logger

from app.agent.graph import build_diagnosis_graph
from app.agent.nodes import NodeContext
from app.agent.prompts import report_to_text
from app.core.config import Settings
from app.core.exceptions import NotFoundError, ValidationFailedError
from app.core.logging import get_logger
from app.integrations.llm import LLMClient
from app.models.conversation import Conversation, Message
from app.models.user import User
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.diagnosis_repo import DiagnosisRepository
from app.services.rag_service import RAGService

logger = get_logger(__name__)


class ConversationService:
    def __init__(
        self,
        settings: Settings,
        conversation_repo: ConversationRepository,
        diagnosis_repo: DiagnosisRepository,
        rag_service: RAGService,
        llm: LLMClient,
    ) -> None:
        self._settings = settings
        self._conversations = conversation_repo
        self._diagnoses = diagnosis_repo
        self._rag = rag_service
        self._llm = llm

    def create(self, user: User, diagnosis_id: int | None = None) -> Conversation:
        if diagnosis_id is not None and not self._diagnoses.get_owned(diagnosis_id, user.id):
            raise NotFoundError("诊断记录不存在")
        return self._conversations.create(user_id=user.id, diagnosis_id=diagnosis_id)

    def get(self, user: User, conversation_id: int) -> Conversation:
        conv = self._conversations.get_owned(conversation_id, user.id)
        if not conv:
            raise NotFoundError("会话不存在")
        return conv

    def list_messages(self, conversation: Conversation) -> list[Message]:
        return self._conversations.list_messages(conversation.id)

    def list(self, user: User, *, page: int = 1, page_size: int = 20) -> tuple[list[Conversation], int]:
        return self._conversations.list_by_user(user.id, page=page, page_size=page_size)

    async def send_message(self, user: User, conversation_id: int, content: str) -> Message:
        conv = self.get(user, conversation_id)
        self._conversations.add_message(conv.id, role="user", content=content)
        # 简单上下文:携带最近 5 条消息作为历史
        history = self._conversations.list_messages(conv.id)[-5:]
        history_text = "\n".join(f"{m.role}: {m.content[:200]}" for m in history[:-1])

        ctx = NodeContext(rag_service=self._rag, llm=self._llm, settings=self._settings, logger=logger)
        graph = build_diagnosis_graph(ctx)
        state = {
            "user_id": user.id,
            "image_urls": [],
            "user_input": f"{history_text}\nuser: {content}" if history_text else content,
            "ocr_result": None,
            "recognition": None,
            "fault_code": None,
            "kb_contexts": [],
            "missing_info": [],
        }
        try:
            result = await graph.ainvoke(state)
            report = result.get("report") or {}
        except Exception as exc:
            logger.exception("对话生成失败: conversation=%s", conversation_id)
            report = {"fault_summary": "生成失败,请稍后重试", "questions": [str(exc)]}
        reply = report_to_text(report)
        return self._conversations.add_message(
            conv.id, role="assistant", content=reply, meta={"report": report}
        )
