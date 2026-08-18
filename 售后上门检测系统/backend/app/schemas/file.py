"""文件上传相关模型。"""
from __future__ import annotations

from pydantic import BaseModel


class FileOut(BaseModel):
    id: int
    url: str
    file_name: str
    size_bytes: int
    mime_type: str

    model_config = {"from_attributes": True}


class FilesUploadOut(BaseModel):
    images: list[FileOut]
