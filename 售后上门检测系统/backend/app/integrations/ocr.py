"""OCR 能力:报错码 / 文字识别。

- OCRProvider:协议;
- MockOCRProvider:确定性 Mock(测试/离线开发);
- MultimodalOCRProvider:基于多模态大模型的实现。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.integrations.llm import LLMClient, LLMMessage

logger = get_logger(__name__)

OCR_PROMPT = """你是设备屏幕 OCR 识别助手。请识别图片中显示屏 / 铭牌 / 标签上的全部文字。
只输出 JSON,格式:{"lines":[{"text":"...","confidence":0.9,"bbox":[x1,y1,x2,y2]}]}
若图片中没有文字,输出 {"lines":[]}。"""


@dataclass
class OCRLine:
    text: str
    confidence: float = 1.0
    bbox: list[float] | None = None


@dataclass
class OCRRawResult:
    text: str
    lines: list[OCRLine] = field(default_factory=list)
    raw: dict | None = None


class OCRProvider(Protocol):
    async def recognize(self, image_bytes: bytes, mime_type: str) -> OCRRawResult: ...


class MockOCRProvider:
    """返回预设 OCR 文本,便于测试诊断链路。"""

    def __init__(self, text: str = "屏幕显示 E1 排水故障", lines: list[OCRLine] | None = None) -> None:
        self._text = text
        self._lines = lines or [OCRLine(text=text, confidence=0.95, bbox=[10, 20, 200, 60])]

    async def recognize(self, image_bytes: bytes, mime_type: str) -> OCRRawResult:
        return OCRRawResult(text=self._text, lines=self._lines)


class MultimodalOCRProvider:
    """调用多模态大模型识别图片文字,解析为 OCRRawResult。"""

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    @staticmethod
    def _image_data_url(image_bytes: bytes, mime_type: str) -> str:
        import base64

        return f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode()}"

    async def recognize(self, image_bytes: bytes, mime_type: str) -> OCRRawResult:
        user_content = f"图片:{self._image_data_url(image_bytes, mime_type)}"
        try:
            raw = await self._llm.chat(
                [LLMMessage(role="system", content=OCR_PROMPT), LLMMessage(role="user", content=user_content)],
                json_mode=True,
            )
            data = json.loads(raw)
        except Exception as exc:
            logger.error("多模态 OCR 解析失败: %s", exc)
            raise ExternalServiceError("OCR 识别结果解析失败") from exc
        lines = [OCRLine(text=item.get("text", ""), confidence=float(item.get("confidence", 0.0)), bbox=item.get("bbox")) for item in data.get("lines", [])]
        text = "\n".join(line.text for line in lines)
        return OCRRawResult(text=text, lines=lines, raw=data)
