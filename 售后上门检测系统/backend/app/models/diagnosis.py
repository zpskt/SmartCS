"""诊断记录表 + 诊断-图片多对多关联表。"""
from __future__ import annotations

from sqlalchemy import BigInteger, Column, ForeignKey, String, Table, Text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy import JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin

# JSON 类型:SQLite 存 TEXT,PostgreSQL 存 JSONB
JSONType = JSON().with_variant(JSONB, "postgresql")

diagnosis_images = Table(
    "diagnosis_images",
    Base.metadata,
    Column("diagnosis_id", BigInteger, ForeignKey("diagnoses.id", ondelete="CASCADE"), primary_key=True),
    Column("image_id", BigInteger, ForeignKey("images.id", ondelete="CASCADE"), primary_key=True),
)

DIAGNOSIS_STATUS = ("pending", "running", "done", "failed")
FEEDBACK_OPTIONS = ("helpful", "not_helpful")


class Diagnosis(Base, TimestampMixin):
    __tablename__ = "diagnoses"

    id: Mapped[int] = mapped_column(primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), nullable=False, index=True)
    fault_code: Mapped[str | None] = mapped_column(String(32), nullable=True, index=True)
    status: Mapped[str] = mapped_column(String(16), default="pending", nullable=False)
    ocr_result: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    recognition_result: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    report: Mapped[dict | None] = mapped_column(JSONType, nullable=True)
    feedback: Mapped[str | None] = mapped_column(String(16), nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    conversation_id: Mapped[int | None] = mapped_column(
        ForeignKey("conversations.id", use_alter=True, name="fk_diagnoses_conversation_id"),
        nullable=True,
    )

    images: Mapped[list["Image"]] = relationship(  # noqa: F821
        secondary=diagnosis_images, lazy="selectin"
    )
