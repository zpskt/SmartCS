"""多模态识别服务:设备 / 型号 / 零件识别结果归一化。"""
from __future__ import annotations

from app.integrations.recognize import Recognizer


class RecognizeService:
    def __init__(self, provider: Recognizer) -> None:
        self._provider = provider

    async def recognize(self, image_bytes: bytes, mime_type: str) -> dict:
        raw = await self._provider.recognize(image_bytes, mime_type)
        return {
            "device_type": raw.device_type,
            "brand": raw.brand,
            "model": raw.model,
            "parts": [
                {"name": p.name, "code": p.code, "confidence": p.confidence, "bbox": p.bbox}
                for p in raw.parts
            ],
        }
