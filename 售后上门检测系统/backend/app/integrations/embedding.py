"""向量化(Embedding)。

- Embedder:协议;
- MockEmbedder:基于哈希的确定性向量(离线测试/开发);
- HTTPEmbedder:OpenAI 兼容 /embeddings 接口。
"""
from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import httpx

from app.core.exceptions import ExternalServiceError
from app.core.logging import get_logger

logger = get_logger(__name__)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...

    def embed_one(self, text: str) -> list[float]: ...


class MockEmbedder:
    """确定性伪向量:对每个词做 sha256 哈希求和后归一化,保证相同文本向量相同。"""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[\w\u4e00-\u9fff]+", text.lower())
        for token in tokens:
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_one(self, text: str) -> list[float]:
        return self._embed(text)


class HTTPEmbedder:
    def __init__(self, base_url: str, api_key: str, model: str, timeout_seconds: float = 30.0) -> None:
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model = model
        self._client = httpx.Client(
            base_url=self._base_url,
            timeout=httpx.Timeout(timeout_seconds),
            headers={"Authorization": f"Bearer {api_key}"} if api_key else {},
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        try:
            resp = self._client.post("/embeddings", json={"model": self._model, "input": texts})
        except httpx.HTTPError as exc:
            raise ExternalServiceError(f"向量化服务请求失败: {exc.__class__.__name__}") from exc
        if resp.status_code != 200:
            raise ExternalServiceError(f"向量化服务返回状态 {resp.status_code}")
        try:
            items = resp.json()["data"]
            return [item["embedding"] for item in sorted(items, key=lambda x: x["index"])]
        except (KeyError, ValueError) as exc:
            raise ExternalServiceError("向量化服务响应格式异常") from exc

    def embed_one(self, text: str) -> list[float]:
        return self.embed([text])[0]
