"""文件上传接口。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile

from app.api.deps import get_current_user, get_file_service
from app.schemas.common import ApiResponse, ok
from app.schemas.file import FileOut, FilesUploadOut
from app.services.file_service import FileService

router = APIRouter(prefix="/files", tags=["files"])


@router.post("/upload", response_model=ApiResponse[FilesUploadOut])
async def upload(
    files: list[UploadFile] = File(...),
    user=Depends(get_current_user),
    service: FileService = Depends(get_file_service),
):
    images = await service.save_upload(files, user.id)
    return ok(
        FilesUploadOut(images=[FileOut.model_validate(img) for img in images]),
        message="上传成功",
    )
