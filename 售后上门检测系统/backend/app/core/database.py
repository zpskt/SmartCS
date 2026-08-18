"""数据库引擎与会话管理。

- 默认 SQLite(开发/测试零依赖),生产可通过 DATABASE_URL 切换 PostgreSQL;
- configure_database() 可在测试中重建引擎,避免模块导入顺序问题。
"""
from __future__ import annotations

from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import Settings, get_settings

_engine = None
_session_factory: sessionmaker | None = None


def configure_database(url: str | None = None) -> None:
    """按 URL 创建/重建全局引擎与会话工厂(幂等,可重复调用)。"""
    global _engine, _session_factory
    url = url or get_settings().database_url
    kwargs: dict = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False}
    _engine = create_engine(url, pool_pre_ping=True, **kwargs)
    _session_factory = sessionmaker(bind=_engine, autoflush=False, autocommit=False, expire_on_commit=False)


def get_engine():
    global _engine
    if _engine is None:
        configure_database()
    return _engine


def get_session_factory() -> sessionmaker:
    global _session_factory
    if _session_factory is None:
        configure_database()
    return _session_factory


def init_db() -> None:
    """创建全部表(开发/测试使用;生产建议 Alembic 迁移)。"""
    from app.models import Base  # noqa: PLC0415 避免循环导入

    Base.metadata.create_all(bind=get_engine())


def get_db():
    """FastAPI 依赖:每个请求一个会话,成功自动提交,失败回滚,最后关闭。"""
    session: Session = get_session_factory()()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()
