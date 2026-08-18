from __future__ import annotations

from app.models.user import User
from app.repositories.base import BaseRepository


class UserRepository(BaseRepository[User]):
    model = User

    def get_by_phone(self, phone: str) -> User | None:
        return self.session.query(User).filter(User.phone == phone).one_or_none()

    def get_by_username(self, username: str) -> User | None:
        return self.session.query(User).filter(User.username == username).one_or_none()

    def get_by_id(self, user_id: int) -> User | None:
        return self.session.get(User, user_id)

    def create(
        self,
        *,
        phone: str,
        password_hash: str,
        name: str = "",
        role: str = "engineer",
        username: str | None = None,
    ) -> User:
        user = User(phone=phone, password_hash=password_hash, name=name, role=role, username=username)
        self.add(user)
        self.flush()
        return user
