"""统一业务异常与 HTTP 错误码。

约定:code 为业务错误码,status_code 为 HTTP 状态码。
所有 AppError 由 main.py 中的全局异常处理器统一转换为
{code, message, data} 结构。
"""
from __future__ import annotations


class AppError(Exception):
    status_code: int = 500
    code: int = 50000
    default_message: str = "服务内部错误"

    def __init__(self, message: str | None = None, *, data=None) -> None:
        self.message = message or self.default_message
        self.data = data
        super().__init__(self.message)


class NotFoundError(AppError):
    status_code = 404
    code = 40400
    default_message = "资源不存在"


class ConflictError(AppError):
    status_code = 409
    code = 40900
    default_message = "资源冲突"


class AuthError(AppError):
    status_code = 401
    code = 40100
    default_message = "未认证或登录已过期"


class PermissionDeniedError(AppError):
    status_code = 403
    code = 40300
    default_message = "无权限执行该操作"


class ValidationFailedError(AppError):
    status_code = 422
    code = 42200
    default_message = "参数校验失败"


class ExternalServiceError(AppError):
    status_code = 502
    code = 50301
    default_message = "外部服务(模型/OCR等)不可用"


class RateLimitError(AppError):
    status_code = 429
    code = 42900
    default_message = "请求过于频繁,请稍后再试"
