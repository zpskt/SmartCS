"""配置模块单元测试。"""
from __future__ import annotations

from app.core.config import Settings, get_settings


def test_defaults():
    s = Settings()
    assert s.app_env == "dev"
    assert s.is_sqlite is True
    assert s.is_prod is False
    assert s.kb_top_k == 5
    assert "image/jpeg" in s.allowed_image_mimes


def test_env_override(monkeypatch):
    monkeypatch.setenv("APP_ENV", "prod")
    monkeypatch.setenv("KB_TOP_K", "10")
    monkeypatch.setenv("LLM_API_KEY", "sk-test")
    s = Settings()
    assert s.app_env == "prod"
    assert s.is_prod is True
    assert s.kb_top_k == 10
    assert s.llm_api_key == "sk-test"


def test_get_settings_cached():
    get_settings.cache_clear()
    a = get_settings()
    b = get_settings()
    assert a is b
    get_settings.cache_clear()
    c = get_settings()
    assert c is not a
