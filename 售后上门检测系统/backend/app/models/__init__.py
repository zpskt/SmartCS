"""ORM 模型汇总(确保 Base.metadata 注册全部表)。"""
from app.models.base import Base, TimestampMixin
from app.models.user import User
from app.models.image import Image
from app.models.diagnosis import Diagnosis, diagnosis_images
from app.models.knowledge import KBDocument, KBChunk, FaultCode
from app.models.conversation import Conversation, Message
from app.models.work_order import WorkOrder
from app.models.case import Case

__all__ = [
    "Base",
    "TimestampMixin",
    "User",
    "Image",
    "Diagnosis",
    "diagnosis_images",
    "KBDocument",
    "KBChunk",
    "FaultCode",
    "Conversation",
    "Message",
    "WorkOrder",
    "Case",
]
