from __future__ import annotations

from app.models.image import Image
from app.repositories.base import BaseRepository


class ImageRepository(BaseRepository[Image]):
    model = Image

    def create(self, *, url: str, object_key: str, file_name: str, size_bytes: int, mime_type: str, checksum: str, created_by: int) -> Image:
        image = Image(
            url=url,
            object_key=object_key,
            file_name=file_name,
            size_bytes=size_bytes,
            mime_type=mime_type,
            checksum=checksum,
            created_by=created_by,
        )
        self.add(image)
        self.flush()
        return image

    def get_owned(self, image_id: int, user_id: int) -> Image | None:
        return (
            self.session.query(Image)
            .filter(Image.id == image_id, Image.created_by == user_id)
            .one_or_none()
        )

    def get_owned_many(self, image_ids: list[int], user_id: int) -> list[Image]:
        if not image_ids:
            return []
        return (
            self.session.query(Image)
            .filter(Image.id.in_(image_ids), Image.created_by == user_id)
            .all()
        )
