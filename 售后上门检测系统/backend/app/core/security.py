"""安全模块:密码哈希、JWT 签发与校验、依赖注入助手。"""
from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any

from jose import JWTError, jwt

from app.core.config import Settings

PASSWORD_ALGO = "pbkdf2_sha256"
TOKEN_TYPE_ACCESS = "access"
TOKEN_TYPE_REFRESH = "refresh"


# ---------- 密码 ----------
def hash_password(password: str, iterations: int | None = None) -> str:
    """使用 PBKDF2-SHA256 哈希密码,返回自描述格式字符串。"""
    iterations = iterations or 600_000
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return (
        f"{PASSWORD_ALGO}${iterations}${base64.b64encode(salt).decode()}${base64.b64encode(digest).decode()}"
    )


def verify_password(password: str, hashed: str) -> bool:
    """校验密码,任何解析失败均返回 False(防异常)。"""
    try:
        algo, iterations, salt_b64, digest_b64 = hashed.split("$")
        if algo != PASSWORD_ALGO:
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            base64.b64decode(salt_b64),
            int(iterations),
        )
        return hmac.compare_digest(digest, base64.b64decode(digest_b64))
    except Exception:
        return False


# ---------- JWT ----------
def _now() -> datetime:
    return datetime.now(timezone.utc)


def create_token(
    settings: Settings,
    user_id: int,
    token_type: str = TOKEN_TYPE_ACCESS,
    expires_delta: timedelta | None = None,
) -> str:
    """签发 JWT;access/refresh 通过 token_type 区分,refresh 不能换取 access 之外的用途。"""
    if expires_delta is None:
        if token_type == TOKEN_TYPE_REFRESH:
            expires_delta = timedelta(days=settings.jwt_refresh_expire_days)
        else:
            expires_delta = timedelta(minutes=settings.jwt_access_expire_minutes)
    now = _now()
    payload: dict[str, Any] = {
        "sub": str(user_id),
        "type": token_type,
        "iat": now,
        "exp": now + expires_delta,
        "jti": secrets.token_hex(8),  # 令牌唯一标识
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm=settings.jwt_algorithm)


def decode_token(settings: Settings, token: str, expected_type: str = TOKEN_TYPE_ACCESS) -> dict[str, Any] | None:
    """解码并校验 JWT;失败返回 None,由调用方决定是否抛 AuthError。"""
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=[settings.jwt_algorithm])
    except JWTError:
        return None
    if payload.get("type") != expected_type:
        return None
    return payload


def issue_token_pair(settings: Settings, user_id: int) -> dict[str, Any]:
    """签发 access + refresh 令牌对。"""
    return {
        "access_token": create_token(settings, user_id, TOKEN_TYPE_ACCESS),
        "refresh_token": create_token(settings, user_id, TOKEN_TYPE_REFRESH),
        "token_type": "bearer",
        "expires_in": settings.jwt_access_expire_minutes * 60,
    }
