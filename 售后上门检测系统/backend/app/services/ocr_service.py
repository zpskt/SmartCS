"""OCR 服务:调用 OCR 提供方并做故障码后处理。"""
from __future__ import annotations

import re
from logging import Logger

from app.core.logging import get_logger
from app.integrations.ocr import OCRProvider

logger = get_logger(__name__)

# 故障码匹配模式(按优先级排列),支持 E1 / F12 / Err-05 / ERR_05 等
FAULT_CODE_PATTERNS = [
    re.compile(r"\b(?:ERR|ERROR)[-_ ]?(\d{1,5})\b", re.IGNORECASE),
    re.compile(r"\b[A-Z]{1,4}[-_ ]?\d{1,5}\b"),
]


class OCRService:
    def __init__(self, provider: OCRProvider) -> None:
        self._provider = provider

    @staticmethod
    def extract_fault_codes(text: str) -> list[str]:
        """从 OCR 文本中提取故障码,保持出现顺序并去重。"""
        codes: list[str] = []
        for pattern in FAULT_CODE_PATTERNS:
            for match in pattern.finditer(text or ""):
                raw = match.group(1) if match.lastindex else match.group(0)
                code = raw.upper()
                if code not in codes:
                    codes.append(code)
        return codes

    async def recognize(self, image_bytes: bytes, mime_type: str) -> dict:
        raw = await self._provider.recognize(image_bytes, mime_type)
        codes = self.extract_fault_codes(raw.text)
        fault_code = codes[0] if codes else None
        confidence = max((line.confidence for line in raw.lines), default=0.0)
        return {
            "raw_text": raw.text,
            "fault_code": fault_code,
            "candidates": codes[1:],
            "confidence": round(confidence, 4),
            "lines": [
                {"text": line.text, "confidence": line.confidence, "bbox": line.bbox}
                for line in raw.lines
            ],
        }
