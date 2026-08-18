"""系统引导:创建默认管理员账号。"""
from __future__ import annotations

from sqlalchemy.orm import Session

from app.core.logging import get_logger
from app.core.security import hash_password
from app.models.user import User

logger = get_logger(__name__)


def seed_default_admin(
    session: Session,
    *,
    username: str = "admin",
    password: str = "123456",
    phone: str = "10000000000",
    name: str = "系统管理员",
) -> User:
    """幂等创建默认管理员账号(已存在则跳过)。"""
    existing = session.query(User).filter(User.username == username).one_or_none()
    if existing:
        return existing
    user = User(
        username=username,
        phone=phone,
        name=name,
        role="admin",
        password_hash=hash_password(password),
    )
    session.add(user)
    session.commit()
    logger.info("已创建默认管理员账号: %s", username)
    return user
