"""FastAPI 应用入口。

- create_app(settings):可注入配置,便于测试;
- lifespan:配置数据库、建表、构建外部依赖单例;
- 全局:请求 ID 中间件、统一异常处理、结构化日志。
"""
from __future__ import annotations

import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from app.api.router import api_router
from app.core.config import Settings, get_settings
from app.core.database import configure_database, get_session_factory, init_db
from app.core.exceptions import AppError
from app.core.logging import get_logger, request_id_var, setup_logging
from app.integrations.factory import (
    build_embedder,
    build_llm_client,
    build_ocr_provider,
    build_recognizer,
    build_storage,
    build_vector_store,
)
from app.integrations.sms import InMemorySmsCodeStore
from app.schemas.common import fail

logger = get_logger(__name__)


def _build_state(app: FastAPI, settings: Settings) -> None:
    """构建外部依赖单例,统一挂在 app.state,便于测试替换。"""
    app.state.settings = settings
    app.state.storage = build_storage(settings)
    app.state.llm_client = build_llm_client(settings)
    app.state.embedder = build_embedder(settings)
    app.state.vector_store = build_vector_store(settings)
    app.state.ocr_provider = build_ocr_provider(settings, app.state.llm_client)
    app.state.recognizer = build_recognizer(settings, app.state.llm_client)
    app.state.sms_store = InMemorySmsCodeStore()


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        configure_database(settings.database_url)
        init_db()
        _build_state(app, settings)
        if settings.seed_admin_enabled:
            from app.core.seed import seed_default_admin

            session = get_session_factory()()
            try:
                seed_default_admin(
                    session,
                    username=settings.seed_admin_username,
                    password=settings.seed_admin_password,
                )
            finally:
                session.close()
        logger.info("应用启动: env=%s db=%s", settings.app_env, settings.database_url)
        yield
        if hasattr(app.state, "llm_client") and hasattr(app.state.llm_client, "aclose"):
            await app.state.llm_client.aclose()
        logger.info("应用关闭")

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        debug=settings.app_debug,
        lifespan=lifespan,
    )
    app.state.settings = settings

    # CORS(生产按域名收紧)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # 请求 ID + 访问日志中间件
    @app.middleware("http")
    async def request_context_middleware(request: Request, call_next):
        request_id = request.headers.get("X-Request-Id") or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        response = None
        try:
            response = await call_next(request)
            return response
        finally:
            duration_ms = round((time.perf_counter() - start) * 1000, 2)
            request_id_var.reset(token)
            if response is not None:
                response.headers["X-Request-Id"] = request_id
            logger.info(
                "http %s %s -> %s (%sms)",
                request.method,
                request.url.path,
                getattr(response, "status_code", "ERR"),
                duration_ms,
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": getattr(response, "status_code", 500),
                    "duration_ms": duration_ms,
                },
            )

    # 统一异常处理
    @app.exception_handler(AppError)
    async def app_error_handler(request: Request, exc: AppError):
        logger.warning(
            "业务异常: code=%s msg=%s",
            exc.code,
            exc.message,
            extra={"error_code": exc.code, "path": request.url.path},
        )
        return JSONResponse(
            status_code=exc.status_code,
            content=fail(exc.code, exc.message, exc.data).model_dump(),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_error_handler(request: Request, exc: RequestValidationError):
        return JSONResponse(
            status_code=422,
            content=fail(42200, "参数校验失败", exc.errors()).model_dump(),
        )

    @app.exception_handler(Exception)
    async def unhandled_error_handler(request: Request, exc: Exception):
        logger.exception("未处理异常: %s %s", request.method, request.url.path)
        return JSONResponse(
            status_code=500,
            content=fail(50000, "服务内部错误").model_dump(),
        )

    app.include_router(api_router, prefix=settings.api_prefix)

    @app.get("/health", tags=["system"])
    def health():
        return {"status": "ok", "app": settings.app_name}

    # 本地存储时挂载静态文件目录,用于访问上传图片
    if settings.storage_backend == "local":
        settings.storage_dir.mkdir(parents=True, exist_ok=True)
        app.mount("/static", StaticFiles(directory=settings.storage_dir), name="static")

    return app


app = create_app()
