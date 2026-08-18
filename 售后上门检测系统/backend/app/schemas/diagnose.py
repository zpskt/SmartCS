"""诊断相关模型:OCR、识别、报告、反馈。"""
from __future__ import annotations

from datetime import datetime

from typing import Literal

from pydantic import BaseModel, Field


# ---------- OCR ----------
class OCRLineOut(BaseModel):
    text: str
    confidence: float = Field(ge=0, le=1)
    bbox: list[float] | None = None


class OCRResultOut(BaseModel):
    raw_text: str
    fault_code: str | None
    candidates: list[str] = []
    confidence: float = 0.0
    lines: list[OCRLineOut] = []


# ---------- 多模态识别 ----------
class PartOut(BaseModel):
    name: str
    code: str | None = None
    confidence: float = Field(ge=0, le=1)
    bbox: list[float] | None = None


class RecognitionResultOut(BaseModel):
    device_type: str | None = None
    brand: str | None = None
    model: str | None = None
    parts: list[PartOut] = []


# ---------- 诊断报告 ----------
class CauseOut(BaseModel):
    cause: str
    probability: Literal["high", "medium", "low"] | None = None
    evidence: str | None = None


class StepOut(BaseModel):
    step: int
    action: str
    note: str | None = None


class RequiredPartOut(BaseModel):
    name: str
    code: str | None = None
    need_replace: bool = False


class ReferenceOut(BaseModel):
    doc_id: int | None = None
    title: str
    page: int | None = None


class DiagnosisReportOut(BaseModel):
    fault_summary: str = ""
    fault_code: str | None = None
    possible_causes: list[CauseOut] = []
    steps: list[StepOut] = []
    parts: list[RequiredPartOut] = []
    references: list[ReferenceOut] = []
    questions: list[str] = []
    confidence: Literal["high", "medium", "low", "unknown"] = "medium"
    disclaimer: str = "以上建议由 AI 生成,请结合现场情况判断"


# ---------- 请求/响应 ----------
class DiagnoseRequest(BaseModel):
    image_ids: list[int] = Field(min_length=1, max_length=9)
    user_input: str = Field(default="", max_length=2000)


class OCRRequest(BaseModel):
    image_id: int


class RecognizeRequest(BaseModel):
    image_id: int


class DiagnoseOut(BaseModel):
    diagnosis_id: int
    status: str
    fault_code: str | None = None
    ocr_result: OCRResultOut | None = None
    recognition: RecognitionResultOut | None = None
    report: DiagnosisReportOut | None = None
    error_message: str | None = None
    feedback: str | None = None
    created_at: datetime | None = None


class FeedbackRequest(BaseModel):
    feedback: Literal["helpful", "not_helpful"]
