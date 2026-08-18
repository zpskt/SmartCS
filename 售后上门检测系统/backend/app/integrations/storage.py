"""对象存储抽象。

- ObjectStorage:协议;
- LocalStorage:本地磁盘实现(开发/测试);
- 生产可替换为 S3 / OSS 适配器。
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import Protocol

from app.core.exceptions import NotFoundError


class ObjectStorage(Protocol):
    def save(self, key: str, data: bytes, content_type: str) -> str: ...

    def read(self, key: str) -> bytes: ...

    def delete(self, key: str) -> None: ...

    def url(self, key: str) -> str: ...


class LocalStorage:
    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _abs_path(self, key: str) -> Path:
        # 防目录穿越:规范化并校验仍位于 root 内
        path = (self.root / key).resolve()
        if not str(path).startswith(str(self.root.resolve())):
            raise ValueError(f"非法的存储 Key: {key}")
        return path

    def save(self, key: str, data: bytes, content_type: str) -> str:
        path = self._abs_path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return self.url(key)

    def read(self, key: str) -> bytes:
        path = self._abs_path(key)
        if not path.exists():
            raise NotFoundError(f"存储对象不存在: {key}")
        return path.read_bytes()

    def delete(self, key: str) -> None:
        path = self._abs_path(key)
        if path.exists():
            path.unlink()

    def url(self, key: str) -> str:
        return f"/static/{key}"
