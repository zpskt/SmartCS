"""依赖注入:组装仓库与服务,统一在此处编排,方便排查与测试替换。"""
from __future__ import annotations

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import Settings, get_settings
from app.core.database import get_db
from app.core.exceptions import AuthError, PermissionDeniedError
from app.core.security import decode_token
from app.integrations.embedding import Embedder
from app.integrations.llm import LLMClient
from app.integrations.ocr import OCRProvider
from app.integrations.recognize import Recognizer
from app.integrations.sms import SmsCodeStore
from app.integrations.storage import ObjectStorage
from app.integrations.vector_store import VectorStore
from app.models.user import User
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

bearer_scheme = HTTPBearer(auto_error=False)


def get_settings_dep() -> Settings:
    return get_settings()


# ---------- 全局单例(由 main.py lifespan 注入 app.state) ----------
def get_app_state(request: Request):
    return request.app.state


def get_llm(request: Request) -> LLMClient:
    return request.app.state.llm_client


def get_embedder(request: Request) -> Embedder:
    return request.app.state.embedder


def get_vector_store(request: Request) -> VectorStore:
    return request.app.state.vector_store


def get_storage(request: Request) -> ObjectStorage:
    return request.app.state.storage


def get_ocr_provider(request: Request) -> OCRProvider:
    return request.app.state.ocr_provider


def get_recognizer(request: Request) -> Recognizer:
    return request.app.state.recognizer


def get_sms_store(request: Request) -> SmsCodeStore:
    return request.app.state.sms_store


# ---------- 仓库 ----------
def get_user_repo(db=Depends(get_db)) -> UserRepository:
    return UserRepository(db)


def get_image_repo(db=Depends(get_db)) -> ImageRepository:
    return ImageRepository(db)


def get_diagnosis_repo(db=Depends(get_db)) -> DiagnosisRepository:
    return DiagnosisRepository(db)


def get_kb_repo(db=Depends(get_db)) -> KnowledgeRepository:
    return KnowledgeRepository(db)


def get_conversation_repo(db=Depends(get_db)) -> ConversationRepository:
    return ConversationRepository(db)


# ---------- 认证 ----------
def get_current_user(
    db=Depends(get_db),
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
    settings: Settings = Depends(get_settings_dep),
) -> User:
    if credentials is None:
        raise AuthError("未登录")
    payload = decode_token(settings, credentials.credentials, expected_type="access")
    if payload is None:
        raise AuthError("登录已过期,请重新登录")
    user = UserRepository(db).get_by_id(int(payload["sub"]))
    if not user:
        raise AuthError("用户不存在")
    return user


def require_admin(user: User = Depends(get_current_user)) -> User:
    if user.role != "admin":
        raise PermissionDeniedError("需要管理员权限")
    return user


# ---------- 服务 ----------
def get_auth_service(
    settings: Settings = Depends(get_settings_dep),
    user_repo: UserRepository = Depends(get_user_repo),
    sms_store: SmsCodeStore = Depends(get_sms_store),
) -> AuthService:
    return AuthService(settings, user_repo, sms_store)


def get_file_service(
    settings: Settings = Depends(get_settings_dep),
    storage: ObjectStorage = Depends(get_storage),
    image_repo: ImageRepository = Depends(get_image_repo),
) -> FileService:
    return FileService(settings, storage, image_repo)


def get_ocr_service(provider: OCRProvider = Depends(get_ocr_provider)) -> OCRService:
    return OCRService(provider)


def get_recognize_service(provider: Recognizer = Depends(get_recognizer)) -> RecognizeService:
    return RecognizeService(provider)


def get_rag_service(
    settings: Settings = Depends(get_settings_dep),
    kb_repo: KnowledgeRepository = Depends(get_kb_repo),
    vector_store: VectorStore = Depends(get_vector_store),
    embedder: Embedder = Depends(get_embedder),
) -> RAGService:
    return RAGService(settings, kb_repo, vector_store, embedder)


def get_diagnose_service(
    settings: Settings = Depends(get_settings_dep),
    diagnosis_repo: DiagnosisRepository = Depends(get_diagnosis_repo),
    image_repo: ImageRepository = Depends(get_image_repo),
    storage: ObjectStorage = Depends(get_storage),
    ocr_service: OCRService = Depends(get_ocr_service),
    recognize_service: RecognizeService = Depends(get_recognize_service),
    rag_service: RAGService = Depends(get_rag_service),
    llm: LLMClient = Depends(get_llm),
) -> DiagnoseService:
    return DiagnoseService(settings, diagnosis_repo, image_repo, storage, ocr_service, recognize_service, rag_service, llm)


def get_conversation_service(
    settings: Settings = Depends(get_settings_dep),
    conversation_repo: ConversationRepository = Depends(get_conversation_repo),
    diagnosis_repo: DiagnosisRepository = Depends(get_diagnosis_repo),
    rag_service: RAGService = Depends(get_rag_service),
    llm: LLMClient = Depends(get_llm),
) -> ConversationService:
    return ConversationService(settings, conversation_repo, diagnosis_repo, rag_service, llm)
