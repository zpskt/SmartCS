"""认证相关请求/响应模型。"""
from __future__ import annotations

from pydantic import BaseModel, Field


class RegisterRequest(BaseModel):
    phone: str = Field(pattern=r"^1\d{10}$", description="手机号(中国大陆 11 位)")
    code: str = Field(min_length=4, max_length=8, description="短信验证码")
    name: str = Field(default="", max_length=64)


class LoginRequest(BaseModel):
    phone: str = Field(pattern=r"^1\d{10}$")
    code: str = Field(min_length=4, max_length=8)


class PasswordLoginRequest(BaseModel):
    """账号密码登录(管理后台默认账号 admin / 123456)。"""

    username: str = Field(min_length=2, max_length=32)
    password: str = Field(min_length=6, max_length=128)


class RefreshRequest(BaseModel):
    refresh_token: str = Field(min_length=16)


class TokenPair(BaseModel):
    access_token: str
    refresh_token: str
    token_type: str = "bearer"
    expires_in: int


class UserOut(BaseModel):
    id: int
    phone: str
    username: str | None = None
    name: str
    role: str

    model_config = {"from_attributes": True}


class AuthResult(BaseModel):
    user: UserOut
    tokens: TokenPair
