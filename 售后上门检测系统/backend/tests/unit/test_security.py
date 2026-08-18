"""安全模块单元测试:密码哈希与 JWT。"""
from __future__ import annotations

from datetime import timedelta

import pytest

from app.core.config import Settings
from app.core.security import (
    TOKEN_TYPE_ACCESS,
    TOKEN_TYPE_REFRESH,
    create_token,
    decode_token,
    hash_password,
    issue_token_pair,
    verify_password,
)

settings = Settings(jwt_secret="unit-test-secret")


def test_hash_and_verify_password():
    hashed = hash_password("secret123")
    assert hashed.startswith("pbkdf2_sha256$")
    assert verify_password("secret123", hashed) is True
    assert verify_password("wrong", hashed) is False


def test_verify_password_malformed():
    assert verify_password("x", "") is False
    assert verify_password("x", "not-a-hash") is False
    assert verify_password("x", "md5$1$c2FsdA==$ZGVlcA==") is False  # 未知算法


def test_jwt_roundtrip():
    token = create_token(settings, user_id=42, token_type=TOKEN_TYPE_ACCESS)
    payload = decode_token(settings, token, expected_type=TOKEN_TYPE_ACCESS)
    assert payload is not None
    assert payload["sub"] == "42"
    assert payload["type"] == TOKEN_TYPE_ACCESS


def test_jwt_type_mismatch():
    access = create_token(settings, user_id=1, token_type=TOKEN_TYPE_ACCESS)
    assert decode_token(settings, access, expected_type=TOKEN_TYPE_REFRESH) is None


def test_jwt_expired():
    token = create_token(settings, user_id=1, token_type=TOKEN_TYPE_ACCESS, expires_delta=timedelta(seconds=-10))
    assert decode_token(settings, token) is None


def test_jwt_tampered():
    token = create_token(settings, user_id=1)
    assert decode_token(settings, token + "x") is None


def test_jwt_wrong_secret():
    token = create_token(settings, user_id=1)
    other = Settings(jwt_secret="other-secret")
    assert decode_token(other, token) is None


def test_issue_token_pair():
    pair = issue_token_pair(settings, user_id=7)
    assert pair["token_type"] == "bearer"
    assert pair["expires_in"] == settings.jwt_access_expire_minutes * 60
    assert decode_token(settings, pair["access_token"]) is not None
    assert decode_token(settings, pair["refresh_token"], expected_type=TOKEN_TYPE_REFRESH) is not None
