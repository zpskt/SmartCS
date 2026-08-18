"""应用配置。

基于 pydantic-settings,支持环境变量 / .env 文件覆盖。
所有配置集中在此处,方便排查与测试注入。
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # 应用
    app_name: str = "field-service-ai-agent"
    app_env: str = "dev"  # dev / test / prod
    app_debug: bool = True
    api_prefix: str = "/api/v1"

    # 安全
    jwt_secret: str = "dev-secret-change-me"
    jwt_algorithm: str = "HS256"
    jwt_access_expire_minutes: int = 120
    jwt_refresh_expire_days: int = 7
    password_iterations: int = 600_000

    # 数据库
    database_url: str = "sqlite:///./data/dev.db"

    # 存储
    storage_backend: str = "local"  # local / s3 / oss
    storage_dir: Path = Path("./data/storage")

    # 大模型(OpenAI 兼容;API Key 为空时自动使用 Mock)
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o"
    llm_timeout_seconds: float = 60.0
    embedding_model: str = "text-embedding-3-small"
    llm_max_tokens: int = 2048

    # 知识库
    kb_top_k: int = 5
    kb_chunk_size: int = 512
    kb_chunk_overlap: int = 64

    # 诊断
    diagnose_timeout_seconds: float = 120.0
    max_upload_mb: int = 20
    max_images_per_diagnose: int = 9

    # 短信(仅非生产环境生效)
    sms_mock_code: str = "123456"
    sms_code_ttl_seconds: int = 300

    # 默认管理员(启动时自动创建,生产建议关闭或立即改密)
    seed_admin_enabled: bool = True
    seed_admin_username: str = "admin"
    seed_admin_password: str = "123456"

    # 日志
    log_level: str = "INFO"
    log_json: bool = True

    # 允许上传的 MIME 类型
    allowed_image_mimes: tuple[str, ...] = (
        "image/jpeg",
        "image/png",
        "image/webp",
        "image/heic",
        "image/bmp",
    )

    @property
    def is_sqlite(self) -> bool:
        return self.database_url.startswith("sqlite")

    @property
    def is_prod(self) -> bool:
        return self.app_env == "prod"


@lru_cache
def get_settings() -> Settings:
    """获取全局配置实例(带缓存,测试中可通过 monkeypatch 重置)。"""
    return Settings()
