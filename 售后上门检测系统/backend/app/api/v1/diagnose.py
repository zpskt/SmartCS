"""诊断接口:发起诊断、查询结果、反馈、单独 OCR / 识别。"""
from __future__ import annotations

from fastapi import APIRouter, Depends, Query

from app.api.deps import (
    get_current_user,
    get_diagnose_service,
    get_image_repo,
    get_ocr_service,
    get_recognize_service,
    get_storage,
)
from app.core.exceptions import NotFoundError
from app.models.diagnosis import Diagnosis
from app.models.user import User
from app.repositories.diagnosis_repo import DiagnosisRepository
from app.repositories.image_repo import ImageRepository
from app.schemas.common import ApiResponse, Page, ok
from app.schemas.diagnose import (
    DiagnoseOut,
    DiagnoseRequest,
    FeedbackRequest,
    OCRRequest,
    OCRResultOut,
    RecognizeRequest,
    RecognitionResultOut,
)
from app.services.diagnose_service import DiagnoseService
from app.services.ocr_service import OCRService
from app.services.recognize_service import RecognizeService

router = APIRouter(prefix="/diagnose", tags=["diagnose"])


def _diagnosis_to_out(diagnosis: Diagnosis) -> DiagnoseOut:
    return DiagnoseOut(
        diagnosis_id=diagnosis.id,
        status=diagnosis.status,
        fault_code=diagnosis.fault_code,
        ocr_result=OCRResultOut.model_validate(diagnosis.ocr_result) if diagnosis.ocr_result else None,
        recognition=RecognitionResultOut.model_validate(diagnosis.recognition_result)
        if diagnosis.recognition_result
        else None,
        report=diagnosis.report,
        error_message=diagnosis.error_message,
        feedback=diagnosis.feedback,
        created_at=diagnosis.created_at,
    )


@router.post("", response_model=ApiResponse[DiagnoseOut])
async def create_diagnosis(
    req: DiagnoseRequest,
    user: User = Depends(get_current_user),
    service: DiagnoseService = Depends(get_diagnose_service),
):
    diagnosis = await service.create_diagnosis(user, req.image_ids, req.user_input)
    return ok(_diagnosis_to_out(diagnosis))


@router.get("", response_model=ApiResponse[Page[DiagnoseOut]])
def list_diagnoses(
    page: int = Query(1, ge=1),
    page_size: int = Query(20, ge=1, le=100),
    user: User = Depends(get_current_user),
    service: DiagnoseService = Depends(get_diagnose_service),
):
    items, total = service.list(user, page=page, page_size=page_size)
    return ok(
        Page(
            items=[_diagnosis_to_out(d) for d in items],
            total=total,
            page=page,
            page_size=page_size,
        )
    )


@router.get("/{diagnosis_id}", response_model=ApiResponse[DiagnoseOut])
def get_diagnosis(
    diagnosis_id: int,
    user: User = Depends(get_current_user),
    service: DiagnoseService = Depends(get_diagnose_service),
):
    diagnosis = service.get_diagnosis(user, diagnosis_id)
    return ok(_diagnosis_to_out(diagnosis))


@router.post("/{diagnosis_id}/feedback", response_model=ApiResponse[DiagnoseOut])
def feedback(
    diagnosis_id: int,
    req: FeedbackRequest,
    user: User = Depends(get_current_user),
    service: DiagnoseService = Depends(get_diagnose_service),
):
    diagnosis = service.set_feedback(user, diagnosis_id, req.feedback)
    return ok(_diagnosis_to_out(diagnosis))


@router.post("/ocr", response_model=ApiResponse[OCRResultOut])
async def ocr_recognize(
    req: OCRRequest,
    user: User = Depends(get_current_user),
    image_repo: ImageRepository = Depends(get_image_repo),
    storage=Depends(get_storage),
    ocr_service: OCRService = Depends(get_ocr_service),
):
    image = image_repo.get_owned(req.image_id, user.id)
    if not image:
        raise NotFoundError("图片不存在或无权限访问")
    result = await ocr_service.recognize(storage.read(image.object_key), image.mime_type)
    return ok(OCRResultOut.model_validate(result))


@router.post("/recognize", response_model=ApiResponse[RecognitionResultOut])
async def recognize(
    req: RecognizeRequest,
    user: User = Depends(get_current_user),
    image_repo: ImageRepository = Depends(get_image_repo),
    storage=Depends(get_storage),
    recognize_service: RecognizeService = Depends(get_recognize_service),
):
    image = image_repo.get_owned(req.image_id, user.id)
    if not image:
        raise NotFoundError("图片不存在或无权限访问")
    result = await recognize_service.recognize(storage.read(image.object_key), image.mime_type)
    return ok(RecognitionResultOut.model_validate(result))
