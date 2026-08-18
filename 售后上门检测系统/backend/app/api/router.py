"""聚合所有 v1 路由。"""
from __future__ import annotations

from fastapi import APIRouter

from app.api.v1 import auth, conversations, diagnose, files, kb

api_router = APIRouter()
api_router.include_router(auth.router, prefix="/auth")
api_router.include_router(files.router)
api_router.include_router(diagnose.router)
api_router.include_router(kb.router)
api_router.include_router(conversations.router)
