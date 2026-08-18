"""大模型客户端。

- LLMClient:协议(Protocol),所有依赖方只依赖该接口;
- OpenAICompatLLMClient:OpenAI 兼容 HTTP 实现;
- MockLLMClient:确定性 Mock,离线测试/本地开发默认使用。
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)


@dataclass
class LLMMessage:
    role: str  # system / user / assistant
    content: str


class LLMClient(Protocol):
    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str: ...

    async def aclose(self) -> None: ...


# 默认诊断报告 JSON(Mock 返回,与 agent/prompts 约定一致)
DEFAULT_REPORT_JSON = json.dumps(
    {
        "fault_summary": "排水故障",
        "fault_code": "E1",
        "possible_causes": [{"cause": "排水泵堵塞", "probability": "high", "evidence": "故障码 E1 对应排水超时"}],
        "steps": [
            {"step": 1, "action": "断电并断开排水管", "note": "注意防水"},
            {"step": 2, "action": "清理排水泵过滤网异物", "note": ""},
        ],
        "parts": [{"name": "排水泵组件", "code": "P-1001", "need_replace": False}],
        "references": [{"doc_id": 1, "title": "XX洗衣机维修手册", "page": 42}],
        "questions": [],
        "confidence": "medium",
        "disclaimer": "以上建议由 AI 生成,请结合现场情况判断",
    },
    ensure_ascii=False,
)


class OpenAICompatLLMClient:
    """OpenAI 兼容接口(/chat/completions)的 HTTP 客户端。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_seconds: float = 60.0,
        max_tokens: int = 2048,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._max_tokens = max_tokens
        self._client = httpx.AsyncClient(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def _payload(self, messages: list[LLMMessage], json_mode: bool, temperature: float, max_tokens: int | None) -> dict:
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": temperature,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        if max_tokens:
            payload["max_tokens"] = max_tokens
        return payload

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        payload = self._payload(messages, json_mode, temperature, max_tokens or self._max_tokens)
        try:
            resp = await self._client.post("/chat/completions", json=payload)
        except httpx.HTTPError as exc:
            logger.error("LLM 请求失败: %s", exc)
            raise ExternalServiceError(f"大模型服务请求失败: {exc.__class__.__name__}") from exc
        if resp.status_code != 200:
            logger.error("LLM 返回异常状态 %s: %s", resp.status_code, resp.text[:500])
            raise ExternalServiceError(f"大模型服务返回状态 {resp.status_code}")
        try:
            data = resp.json()
            return data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, ValueError) as exc:
            raise ExternalServiceError("大模型服务响应格式异常") from exc

    async def aclose(self) -> None:
        await self._client.aclose()


class MockLLMClient:
    """确定性 Mock:返回预设响应(默认诊断报告),可按 (json_mode, 消息数) 队列返回不同结果。"""

    def __init__(self, responses: list[str] | None = None, default_response: str | None = None) -> None:
        self.responses: list[str] = responses or []
        self.default_response: str = default_response or DEFAULT_REPORT_JSON
        self.calls: list[tuple[list[LLMMessage], bool]] = []  # 记录调用,便于断言

    async def chat(
        self,
        messages: list[LLMMessage],
        *,
        json_mode: bool = False,
        temperature: float = 0.2,
        max_tokens: int | None = None,
    ) -> str:
        self.calls.append((messages, json_mode))
        if self.responses:
            return self.responses.pop(0)
        return self.default_response

    async def aclose(self) -> None:
        return None
