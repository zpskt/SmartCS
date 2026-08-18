"""认证接口:注册、登录、刷新、当前用户。"""
from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import get_auth_service, get_current_user
from app.schemas.auth import (
    AuthResult,
    LoginRequest,
    PasswordLoginRequest,
    RefreshRequest,
    RegisterRequest,
    TokenPair,
    UserOut,
)
from app.schemas.common import ApiResponse, ok
from app.services.auth_service import AuthService

router = APIRouter(tags=["auth"])


@router.post("/register", response_model=ApiResponse[AuthResult])
def register(req: RegisterRequest, service: AuthService = Depends(get_auth_service)):
    user, tokens = service.register(phone=req.phone, code=req.code, name=req.name)
    return ok(
        AuthResult(user=UserOut.model_validate(user), tokens=TokenPair(**tokens)),
        message="注册成功",
    )


@router.post("/login", response_model=ApiResponse[AuthResult])
def login(req: LoginRequest, service: AuthService = Depends(get_auth_service)):
    user, tokens = service.login(phone=req.phone, code=req.code)
    return ok(
        AuthResult(user=UserOut.model_validate(user), tokens=TokenPair(**tokens)),
        message="登录成功",
    )


@router.post("/login/password", response_model=ApiResponse[AuthResult])
def login_by_password(req: PasswordLoginRequest, service: AuthService = Depends(get_auth_service)):
    """账号密码登录,管理后台默认账号 admin / 123456。"""
    user, tokens = service.login_with_password(username=req.username, password=req.password)
    return ok(
        AuthResult(user=UserOut.model_validate(user), tokens=TokenPair(**tokens)),
        message="登录成功",
    )


@router.post("/refresh", response_model=ApiResponse[TokenPair])
def refresh(req: RefreshRequest, service: AuthService = Depends(get_auth_service)):
    return ok(TokenPair(**service.refresh(req.refresh_token)))


@router.get("/me", response_model=ApiResponse[UserOut])
def me(user=Depends(get_current_user)):
    return ok(UserOut.model_validate(user))
