"""诊断图状态定义(LangGraph State 协议)。"""
from __future__ import annotations

from typing import TypedDict


class DiagnosisState(TypedDict, total=False):
    # 输入
    user_id: int
    image_urls: list[str]
    user_input: str
    conversation_id: int | None

    # 识别结果(由 parse_input 归一化)
    ocr_result: dict | None
    recognition: dict | None
    fault_code: str | None

    # 推理中间产物
    kb_contexts: list[dict]
    missing_info: list[str]

    # 输出
    report: dict | None
    error: str | None
