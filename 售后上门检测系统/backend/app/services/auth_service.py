"""认证服务:注册、登录、刷新 Token、用户信息。"""
from __future__ import annotations

from app.core.config import Settings
from app.core.exceptions import AuthError, ConflictError, NotFoundError
from app.core.logging import get_logger
from app.core.security import decode_token, issue_token_pair, verify_password
from app.integrations.sms import SmsCodeStore
from app.models.user import User
from app.repositories.user_repo import UserRepository

logger = get_logger(__name__)


class AuthService:
    def __init__(self, settings: Settings, user_repo: UserRepository, sms_store: SmsCodeStore) -> None:
        self._settings = settings
        self._users = user_repo
        self._sms = sms_store

    def _verify_sms(self, phone: str, code: str) -> None:
        """验证短信验证码;非生产环境支持 mock 验证码,便于联调。"""
        if not self._settings.is_prod and code == self._settings.sms_mock_code:
            return
        if not self._sms.verify(phone, code):
            raise AuthError("验证码错误或已过期")

    def register(self, *, phone: str, code: str, name: str = "") -> tuple[User, dict]:
        """注册并直接签发令牌对(验证码一次性消费,避免二次校验)。"""
        self._verify_sms(phone, code)
        if self._users.get_by_phone(phone):
            raise ConflictError("该手机号已注册")
        # MVP 采用验证码登录,密码字段保留供后续扩展
        user = self._users.create(phone=phone, password_hash="", name=name)
        tokens = issue_token_pair(self._settings, user.id)
        logger.info("新用户注册: id=%s phone=%s", user.id, phone)
        return user, tokens

    def login(self, *, phone: str, code: str) -> tuple[User, dict]:
        self._verify_sms(phone, code)
        user = self._users.get_by_phone(phone)
        if not user:
            raise NotFoundError("用户未注册,请先注册")
        tokens = issue_token_pair(self._settings, user.id)
        return user, tokens

    def login_with_password(self, *, username: str, password: str) -> tuple[User, dict]:
        """账号密码登录(管理后台)。"""
        user = self._users.get_by_username(username)
        if not user or not verify_password(password, user.password_hash):
            raise AuthError("用户名或密码错误")
        tokens = issue_token_pair(self._settings, user.id)
        logger.info("账号密码登录成功: id=%s username=%s", user.id, username)
        return user, tokens

    def refresh(self, refresh_token: str) -> dict:
        payload = decode_token(self._settings, refresh_token, expected_type="refresh")
        if not payload:
            raise AuthError("刷新令牌无效或已过期")
        user_id = int(payload["sub"])
        if not self._users.get_by_id(user_id):
            raise AuthError("用户不存在")
        return issue_token_pair(self._settings, user_id)

    def get_user(self, user_id: int) -> User:
        user = self._users.get_by_id(user_id)
        if not user:
            raise NotFoundError("用户不存在")
        return user
