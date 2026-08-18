"""多模态零件 / 型号识别。

- Recognizer:协议;
- MockRecognizer:确定性 Mock;
- MultimodalRecognizer:基于多模态大模型。
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Protocol

from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger
from app.integrations.llm import LLMClient, LLMMessage

logger = get_logger(__name__)

RECOGNIZE_PROMPT = """你是家电设备识别助手。请识别图片中的设备类型、品牌、型号及关键零件。
只输出 JSON,格式:
{"device_type":"洗衣机","brand":"XX","model":"XX-1000","parts":[{"name":"排水泵","code":"P-1001","confidence":0.9,"bbox":[x1,y1,x2,y2]}]}
无法识别时对应字段填 null 或空数组。"""


@dataclass
class Part:
    name: str
    confidence: float = 0.5
    code: str | None = None
    bbox: list[float] | None = None


@dataclass
class RecognitionRawResult:
    device_type: str | None = None
    brand: str | None = None
    model: str | None = None
    parts: list[Part] = field(default_factory=list)
    raw: dict | None = None


class Recognizer(Protocol):
    async def recognize(self, image_bytes: bytes, mime_type: str) -> RecognitionRawResult: ...


class MockRecognizer:
    def __init__(self, device_type: str = "洗衣机", brand: str = "XX", model: str = "XX-1000") -> None:
        self._device_type = device_type
        self._brand = brand
        self._model = model

    async def recognize(self, image_bytes: bytes, mime_type: str) -> RecognitionRawResult:
        return RecognitionRawResult(
            device_type=self._device_type,
            brand=self._brand,
            model=self._model,
            parts=[Part(name="排水泵", confidence=0.9, code="P-1001")],
        )


class MultimodalRecognizer:
    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    @staticmethod
    def _image_data_url(image_bytes: bytes, mime_type: str) -> str:
        import base64

        return f"data:{mime_type};base64,{base64.b64encode(image_bytes).decode()}"

    async def recognize(self, image_bytes: bytes, mime_type: str) -> RecognitionRawResult:
        user_content = f"图片:{self._image_data_url(image_bytes, mime_type)}"
        try:
            raw = await self._llm.chat(
                [LLMMessage(role="system", content=RECOGNIZE_PROMPT), LLMMessage(role="user", content=user_content)],
                json_mode=True,
            )
            data = json.loads(raw)
        except Exception as exc:
            logger.error("多模态识别解析失败: %s", exc)
            raise ExternalServiceError("零件识别结果解析失败") from exc
        parts = [
            Part(name=item.get("name", ""), confidence=float(item.get("confidence", 0.0)), code=item.get("code"), bbox=item.get("bbox"))
            for item in data.get("parts", [])
        ]
        return RecognitionRawResult(
            device_type=data.get("device_type"),
            brand=data.get("brand"),
            model=data.get("model"),
            parts=parts,
            raw=data,
        )
