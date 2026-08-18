"""全局测试夹具:配置、数据库、测试客户端、常用依赖组装。"""
from __future__ import annotations

import io

import pytest
from fastapi import UploadFile
from starlette.datastructures import Headers

from app.core.config import Settings
from app.core.database import configure_database, get_engine, get_session_factory
from app.integrations.embedding import MockEmbedder
from app.integrations.llm import MockLLMClient
from app.integrations.ocr import MockOCRProvider
from app.integrations.recognize import MockRecognizer
from app.integrations.storage import LocalStorage
from app.integrations.vector_store import InMemoryVectorStore
from app.models import Base
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.diagnosis_repo import DiagnosisRepository
from app.repositories.image_repo import ImageRepository
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.user_repo import UserRepository
from app.services.ocr_service import OCRService
from app.services.rag_service import RAGService
from app.services.recognize_service import RecognizeService


@pytest.fixture
def settings(tmp_path: object) -> Settings:
    """每个测试使用独立 tmp 目录与 SQLite,互不干扰。"""
    return Settings(
        app_env="test",
        database_url=f"sqlite:///{tmp_path}/test.db",
        storage_dir=tmp_path / "storage",
        jwt_secret="test-secret",
        jwt_access_expire_minutes=60,
        jwt_refresh_expire_days=7,
        sms_mock_code="123456",
        log_json=False,
        kb_chunk_size=200,
        kb_chunk_overlap=20,
        max_upload_mb=20,
        max_images_per_diagnose=9,
    )


@pytest.fixture
def db(settings: Settings):
    """独立的数据库会话(自动建表/清理)。"""
    configure_database(settings.database_url)
    Base.metadata.create_all(bind=get_engine())
    session = get_session_factory()()
    yield session
    session.close()
    Base.metadata.drop_all(bind=get_engine())


@pytest.fixture
def app(settings: Settings):
    from app.main import create_app

    return create_app(settings)


@pytest.fixture
def client(app):
    from fastapi.testclient import TestClient

    with TestClient(app) as c:
        yield c


# ---------- 数据工厂 ----------
@pytest.fixture
def make_user(db):
    def _make(phone: str = "13800000001", name: str = "测试用户", role: str = "engineer"):
        user = UserRepository(db).create(phone=phone, password_hash="unused", name=name, role=role)
        db.commit()
        return user

    return _make


@pytest.fixture
def make_admin(make_user):
    def _make(phone: str = "13800000002", name: str = "管理员"):
        return make_user(phone=phone, name=name, role="admin")

    return _make


@pytest.fixture
def make_image(db, make_user):
    def _make(user_id: int | None = None, content: bytes = b"fake-image", mime: str = "image/jpeg"):
        from app.core.database import get_session_factory
        from app.integrations.storage import LocalStorage
        from pathlib import Path

        import uuid

        user_id = user_id or make_user().id
        storage = LocalStorage(Path("/tmp"))  # 仅生成对象,实际落盘用临时目录
        key = f"images/{user_id}/test/{uuid.uuid4().hex}.jpg"
        url = storage.save(key, content, mime)
        img = ImageRepository(db).create(
            url=url,
            object_key=key,
            file_name="test.jpg",
            size_bytes=len(content),
            mime_type=mime,
            checksum="abc",
            created_by=user_id,
        )
        db.commit()
        return img

    return _make


# ---------- 服务组装 ----------
def build_rag_service(settings: Settings, db) -> RAGService:
    return RAGService(
        settings=settings,
        kb_repo=KnowledgeRepository(db),
        vector_store=InMemoryVectorStore(),
        embedder=MockEmbedder(),
    )


@pytest.fixture
def rag_service(settings, db) -> RAGService:
    return build_rag_service(settings, db)


@pytest.fixture
def llm() -> MockLLMClient:
    return MockLLMClient()


def make_upload_file(data: bytes = b"fake-image-bytes", filename: str = "a.jpg", content_type: str = "image/jpeg") -> UploadFile:
    return UploadFile(
        file=io.BytesIO(data),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )
