"""短信验证码存储(生产建议替换为 Redis / 短信服务)。

- SmsCodeStore:协议;
- InMemorySmsCodeStore:内存实现(单实例可用,生产用 Redis 实现同一协议)。
"""
from __future__ import annotations

import secrets
import threading
import time
from typing import Protocol


class SmsCodeStore(Protocol):
    def generate(self, phone: str, ttl_seconds: int = 300) -> str: ...

    def verify(self, phone: str, code: str) -> bool: ...


class InMemorySmsCodeStore:
    def __init__(self) -> None:
        self._codes: dict[str, tuple[str, float]] = {}
        self._lock = threading.RLock()

    def generate(self, phone: str, ttl_seconds: int = 300) -> str:
        code = f"{secrets.randbelow(1_000_000):06d}"
        with self._lock:
            self._codes[phone] = (code, time.monotonic() + ttl_seconds)
        return code

    def verify(self, phone: str, code: str) -> bool:
        with self._lock:
            item = self._codes.pop(phone, None)
        if not item:
            return False
        saved, expires_at = item
        if time.monotonic() > expires_at:
            return False
        return secrets.compare_digest(saved, code)
