"""文件服务:校验、存储、元数据落库。"""
from __future__ import annotations

import hashlib
import uuid
from datetime import date
from pathlib import Path

from fastapi import UploadFile

from app.core.config import Settings
from app.core.exceptions import ValidationFailedError
from app.core.logging import get_logger
from app.integrations.storage import ObjectStorage
from app.models.image import Image
from app.repositories.image_repo import ImageRepository

logger = get_logger(__name__)

MIME_EXT_MAP = {
    "image/jpeg": "jpg",
    "image/png": "png",
    "image/webp": "webp",
    "image/heic": "heic",
    "image/bmp": "bmp",
}


class FileService:
    def __init__(self, settings: Settings, storage: ObjectStorage, image_repo: ImageRepository) -> None:
        self._settings = settings
        self._storage = storage
        self._images = image_repo

    def _validate(self, mime_type: str, size: int) -> str:
        if mime_type not in self._settings.allowed_image_mimes:
            raise ValidationFailedError(f"不支持的图片类型: {mime_type or 'unknown'}")
        max_bytes = self._settings.max_upload_mb * 1024 * 1024
        if size > max_bytes:
            raise ValidationFailedError(
                f"图片超过大小限制({self._settings.max_upload_mb}MB)"
            )
        return MIME_EXT_MAP[mime_type]

    async def save_upload(self, files: list[UploadFile], user_id: int) -> list[Image]:
        saved: list[Image] = []
        for file in files:
            data = await file.read()
            mime_type = file.content_type or ""
            ext = self._validate(mime_type, len(data))
            checksum = hashlib.sha256(data).hexdigest()
            object_key = f"images/{user_id}/{date.today().isoformat()}/{uuid.uuid4().hex}.{ext}"
            url = self._storage.save(object_key, data, mime_type)
            image = self._images.create(
                url=url,
                object_key=object_key,
                file_name=file.filename or f"{uuid.uuid4().hex}.{ext}",
                size_bytes=len(data),
                mime_type=mime_type,
                checksum=checksum,
                created_by=user_id,
            )
            saved.append(image)
            logger.info("图片上传成功: id=%s key=%s size=%s", image.id, object_key, len(data))
        return saved
