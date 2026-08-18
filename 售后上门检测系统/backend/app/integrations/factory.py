"""按配置构建外部依赖实例。

设计:LLM API Key 为空时自动使用 Mock 实现,保证本地开发 / 测试零外部依赖;
生产配置好 Key 后自动切换为真实实现。
"""
from __future__ import annotations

from app.core.config import Settings
from app.core.exceptions import ExternalServiceError
from app.integrations.embedding import Embedder, HTTPEmbedder, MockEmbedder
from app.integrations.llm import LLMClient, MockLLMClient, OpenAICompatLLMClient
from app.integrations.ocr import MockOCRProvider, MultimodalOCRProvider, OCRProvider
from app.integrations.recognize import MockRecognizer, MultimodalRecognizer, Recognizer
from app.integrations.storage import LocalStorage, ObjectStorage
from app.integrations.vector_store import InMemoryVectorStore, VectorStore


def build_llm_client(settings: Settings) -> LLMClient:
    if settings.llm_api_key:
        return OpenAICompatLLMClient(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.llm_model,
            timeout_seconds=settings.llm_timeout_seconds,
            max_tokens=settings.llm_max_tokens,
        )
    return MockLLMClient()


def build_embedder(settings: Settings) -> Embedder:
    if settings.llm_api_key:
        return HTTPEmbedder(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            model=settings.embedding_model,
        )
    return MockEmbedder()


def build_vector_store(settings: Settings) -> VectorStore:
    # MVP 使用内存实现;生产可扩展 qdrant/milvus 分支
    return InMemoryVectorStore()


def build_storage(settings: Settings) -> ObjectStorage:
    if settings.storage_backend == "local":
        return LocalStorage(settings.storage_dir)
    raise ExternalServiceError(f"暂不支持的存储后端: {settings.storage_backend}")


def build_ocr_provider(settings: Settings, llm: LLMClient) -> OCRProvider:
    if settings.llm_api_key:
        return MultimodalOCRProvider(llm)
    return MockOCRProvider()


def build_recognizer(settings: Settings, llm: LLMClient) -> Recognizer:
    if settings.llm_api_key:
        return MultimodalRecognizer(llm)
    return MockRecognizer()
