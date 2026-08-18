"""服务层单元测试:auth / file / ocr / recognize / rag / diagnose / conversation。"""
from __future__ import annotations

import uuid

import pytest

from app.core.config import Settings
from app.core.exceptions import (
    AuthError,
    ConflictError,
    ExternalServiceError,
    NotFoundError,
    ValidationFailedError,
)
from app.integrations.llm import MockLLMClient
from app.integrations.ocr import MockOCRProvider, OCRLine
from app.integrations.recognize import MockRecognizer
from app.integrations.sms import InMemorySmsCodeStore
from app.integrations.storage import LocalStorage
from app.integrations.vector_store import InMemoryVectorStore
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.diagnosis_repo import DiagnosisRepository
from app.repositories.image_repo import ImageRepository
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.user_repo import UserRepository
from app.services.auth_service import AuthService
from app.services.conversation_service import ConversationService
from app.services.diagnose_service import DiagnoseService
from app.services.file_service import FileService
from app.services.ocr_service import OCRService
from app.services.rag_service import RAGService
from app.services.recognize_service import RecognizeService

from tests.conftest import build_rag_service, make_upload_file


def make_auth_service(settings: Settings, db) -> AuthService:
    return AuthService(settings, UserRepository(db), InMemorySmsCodeStore())


# ================= AuthService =================
def test_register_success(settings, db):
    service = make_auth_service(settings, db)
    user, tokens = service.register(phone="13800000001", code="123456", name="张工")
    assert user.phone == "13800000001"
    assert user.role == "engineer"
    assert tokens["access_token"] and tokens["refresh_token"]


def test_register_duplicate(settings, db):
    service = make_auth_service(settings, db)
    service.register(phone="13800000001", code="123456")
    with pytest.raises(ConflictError):
        service.register(phone="13800000001", code="123456")


def test_register_invalid_code(settings, db):
    service = make_auth_service(settings, db)
    with pytest.raises(AuthError):
        service.register(phone="13800000001", code="999999")


def test_login_and_refresh(settings, db):
    service = make_auth_service(settings, db)
    service.register(phone="13800000001", code="123456")
    user, tokens = service.login(phone="13800000001", code="123456")
    assert user.id > 0
    new_tokens = service.refresh(tokens["refresh_token"])
    assert new_tokens["access_token"] != tokens["access_token"]
    # 用 access token 当 refresh 应失败
    with pytest.raises(AuthError):
        service.refresh(tokens["access_token"])


def test_login_unregistered(settings, db):
    service = make_auth_service(settings, db)
    with pytest.raises(NotFoundError):
        service.login(phone="13800000001", code="123456")


# ================= 密码登录 / 种子账号 =================
def test_login_with_password(settings, db):
    from app.core.security import hash_password

    repo = UserRepository(db)
    repo.create(phone="13800000005", username="admin", password_hash=hash_password("123456"), name="管理员", role="admin")
    db.commit()
    service = make_auth_service(settings, db)
    user, tokens = service.login_with_password(username="admin", password="123456")
    assert user.role == "admin"
    assert tokens["access_token"]


def test_login_with_password_wrong(settings, db):
    from app.core.security import hash_password

    repo = UserRepository(db)
    repo.create(phone="13800000005", username="admin", password_hash=hash_password("123456"), name="管理员")
    db.commit()
    service = make_auth_service(settings, db)
    with pytest.raises(AuthError):
        service.login_with_password(username="admin", password="wrong-password")
    with pytest.raises(AuthError):
        service.login_with_password(username="nobody", password="123456")


def test_seed_default_admin_idempotent(db):
    from app.core.seed import seed_default_admin

    admin = seed_default_admin(db, username="admin", password="123456")
    assert admin.role == "admin"
    again = seed_default_admin(db, username="admin", password="123456")
    assert again.id == admin.id
    from app.models.user import User

    assert db.query(User).filter(User.username == "admin").count() == 1


# ================= FileService =================
async def test_file_service_save(settings, db, make_user):
    user = make_user()
    service = FileService(settings, LocalStorage(settings.storage_dir), ImageRepository(db))
    files = [make_upload_file(b"hello", content_type="image/jpeg")]
    images = await service.save_upload(files, user.id)
    assert len(images) == 1
    assert images[0].mime_type == "image/jpeg"
    assert (settings.storage_dir / images[0].object_key).exists()


async def test_file_service_invalid_mime(settings, db, make_user):
    user = make_user()
    service = FileService(settings, LocalStorage(settings.storage_dir), ImageRepository(db))
    with pytest.raises(ValidationFailedError):
        await service.save_upload([make_upload_file(b"x", content_type="text/plain")], user.id)


async def test_file_service_oversize(tmp_path, db, make_user):
    small = Settings(app_env="test", storage_dir=tmp_path / "storage", max_upload_mb=1)
    user = make_user()
    service = FileService(small, LocalStorage(small.storage_dir), ImageRepository(db))
    with pytest.raises(ValidationFailedError):
        await service.save_upload([make_upload_file(b"x" * (1024 * 1024 + 1), content_type="image/jpeg")], user.id)


# ================= OCR / Recognize =================
def test_ocr_extract_fault_codes():
    codes = OCRService.extract_fault_codes("屏幕显示 E1 和 F12, 并提示 Err-05")
    assert codes == ["05", "E1", "F12"] or set(codes) == {"E1", "F12", "05"}


async def test_ocr_service_recognize():
    provider = MockOCRProvider(text="E1", lines=[OCRLine(text="E1", confidence=0.9)])
    result = await OCRService(provider).recognize(b"x", "image/jpeg")
    assert result["fault_code"] == "E1"
    assert result["confidence"] == 0.9


async def test_recognize_service():
    result = await RecognizeService(MockRecognizer()).recognize(b"x", "image/jpeg")
    assert result["device_type"] == "洗衣机"
    assert result["parts"][0]["name"] == "排水泵"


# ================= RAGService =================
def test_chunk_text_overlap(settings):
    from app.integrations.embedding import MockEmbedder
    from app.services.rag_service import RAGService

    s = Settings(app_env="test", kb_chunk_size=50, kb_chunk_overlap=10)
    rag = RAGService(s, KnowledgeRepository(None), InMemoryVectorStore(), MockEmbedder())  # type: ignore[arg-type]
    chunks = rag._chunk_text("第一段内容。" + "长文本" * 40 + "\n\n第二段内容。")
    assert len(chunks) >= 2
    # 验证重叠:后一块开头应包含前一块尾部
    assert chunks[1].startswith(chunks[0][-10:]) or chunks[0][-10:] in chunks[1]


def test_parse_fault_code_table():
    from app.services.rag_service import RAGService
    rows = RAGService._parse_fault_code_table("# 注释\nE1|排水故障|清理过滤网\nF12 |进水超时|检查进水阀\nbad line")
    assert rows == [
        {"code": "E1", "description": "排水故障", "solution": "清理过滤网"},
        {"code": "F12", "description": "进水超时", "solution": "检查进水阀"},
    ]


def test_rag_ingest_and_search(settings, db):
    rag = build_rag_service(settings, db)
    doc = rag.ingest_document(
        title="故障码表",
        doc_type="fault_code_table",
        content="E1|排水故障|清理排水泵过滤网\nF12|进水超时|检查进水阀",
        brand="XX",
        model="XX-1000",
    )
    assert doc.status == "ready"
    assert doc.chunk_count >= 1

    hits = rag.search(query="排水慢", fault_code="E1", brand="XX", model="XX-1000")
    assert hits, "应至少命中故障码对照表"
    assert hits[0]["doc_title"] == "故障码对照表 E1"
    assert hits[0]["score"] == 1.0


def test_rag_delete_document(settings, db):
    rag = build_rag_service(settings, db)
    doc = rag.ingest_document(title="手册", doc_type="manual", content="第一章\n\n排水泵检修步骤。")
    rag.delete_document(doc.id)
    hits = rag.search(query="排水泵")
    assert all(h["doc_id"] != doc.id for h in hits)


# ================= DiagnoseService =================
def _create_stored_image(settings, db, user, content: bytes = b"fake-image"):
    storage = LocalStorage(settings.storage_dir)
    key = f"images/{user.id}/test/{uuid.uuid4().hex}.jpg"
    url = storage.save(key, content, "image/jpeg")
    img = ImageRepository(db).create(
        url=url, object_key=key, file_name="a.jpg", size_bytes=len(content),
        mime_type="image/jpeg", checksum="x", created_by=user.id,
    )
    db.commit()
    return img


def build_diagnose_service(settings, db, llm=None):
    return DiagnoseService(
        settings=settings,
        diagnosis_repo=DiagnosisRepository(db),
        image_repo=ImageRepository(db),
        storage=LocalStorage(settings.storage_dir),
        ocr_service=OCRService(MockOCRProvider(text="E1")),
        recognize_service=RecognizeService(MockRecognizer()),
        rag_service=build_rag_service(settings, db),
        llm=llm or MockLLMClient(),
    )


async def test_diagnose_service_success(settings, db, make_user):
    user = make_user()
    img = _create_stored_image(settings, db, user)
    service = build_diagnose_service(settings, db)
    diag = await service.create_diagnosis(user, [img.id], "洗衣机排水慢")
    assert diag.status == "done"
    assert diag.fault_code == "E1"
    assert diag.report["fault_summary"] == "排水故障"
    assert len(diag.images) == 1


async def test_diagnose_service_missing_images(settings, db, make_user):
    user = make_user()
    service = build_diagnose_service(settings, db)
    with pytest.raises(NotFoundError):
        await service.create_diagnosis(user, [9999], "x")


async def test_diagnose_service_llm_failure(settings, db, make_user):
    class FailingLLM:
        async def chat(self, *args, **kwargs):
            raise ExternalServiceError("模型超时")

    user = make_user()
    img = _create_stored_image(settings, db, user)
    service = build_diagnose_service(settings, db, llm=FailingLLM())
    with pytest.raises(ExternalServiceError):
        await service.create_diagnosis(user, [img.id], "x")
    diag = service.get_diagnosis(user, 1)
    assert diag.status == "failed"
    assert diag.error_message


def test_diagnose_service_feedback(settings, db, make_user):
    user = make_user()
    img = _create_stored_image(settings, db, user)
    service = build_diagnose_service(settings, db)
    diag = service._diagnoses.create(user_id=user.id)
    service._diagnoses.attach_images(diag, [img.id])
    db.commit()
    updated = service.set_feedback(user, diag.id, "helpful")
    assert updated.feedback == "helpful"
    with pytest.raises(NotFoundError):
        other = UserRepository(db).create(phone="13800000111", password_hash="x", name="o")
        db.commit()
        service.get_diagnosis(other, diag.id)


# ================= ConversationService =================
def build_conversation_service(settings, db, llm=None):
    return ConversationService(
        settings=settings,
        conversation_repo=ConversationRepository(db),
        diagnosis_repo=DiagnosisRepository(db),
        rag_service=build_rag_service(settings, db),
        llm=llm or MockLLMClient(),
    )


async def test_conversation_create_and_send(settings, db, make_user):
    user = make_user()
    service = build_conversation_service(settings, db)
    conv = service.create(user)
    msg = await service.send_message(user, conv.id, "需要换什么零件?")
    assert msg.role == "assistant"
    assert "故障概述" in msg.content
    messages = service.list_messages(conv)
    assert [m.role for m in messages] == ["user", "assistant"]


def test_conversation_ownership(settings, db, make_user):
    u1 = make_user(phone="13800000001")
    u2 = make_user(phone="13800000003")
    service = build_conversation_service(settings, db)
    conv = service.create(u1)
    with pytest.raises(NotFoundError):
        service.get(u2, conv.id)
