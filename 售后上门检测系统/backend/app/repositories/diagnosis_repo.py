from __future__ import annotations

from app.models.diagnosis import Diagnosis, diagnosis_images
from app.repositories.base import BaseRepository


class DiagnosisRepository(BaseRepository[Diagnosis]):
    model = Diagnosis

    def create(self, *, user_id: int, status: str = "pending") -> Diagnosis:
        diagnosis = Diagnosis(user_id=user_id, status=status)
        self.add(diagnosis)
        self.flush()
        return diagnosis

    def get_owned(self, diagnosis_id: int, user_id: int) -> Diagnosis | None:
        return (
            self.session.query(Diagnosis)
            .filter(Diagnosis.id == diagnosis_id, Diagnosis.user_id == user_id)
            .one_or_none()
        )

    def attach_images(self, diagnosis: Diagnosis, image_ids: list[int]) -> None:
        for image_id in image_ids:
            self.session.execute(
                diagnosis_images.insert().values(diagnosis_id=diagnosis.id, image_id=image_id)
            )
        self.session.flush()

    def update_result(
        self,
        diagnosis: Diagnosis,
        *,
        status: str,
        fault_code: str | None = None,
        ocr_result: dict | None = None,
        recognition_result: dict | None = None,
        report: dict | None = None,
        error_message: str | None = None,
    ) -> Diagnosis:
        diagnosis.status = status
        if fault_code is not None:
            diagnosis.fault_code = fault_code
        if ocr_result is not None:
            diagnosis.ocr_result = ocr_result
        if recognition_result is not None:
            diagnosis.recognition_result = recognition_result
        if report is not None:
            diagnosis.report = report
        diagnosis.error_message = error_message
        self.flush()
        return diagnosis

    def set_feedback(self, diagnosis: Diagnosis, feedback: str) -> Diagnosis:
        diagnosis.feedback = feedback
        self.flush()
        return diagnosis

    def list_by_user(self, user_id: int, *, page: int = 1, page_size: int = 20) -> tuple[list[Diagnosis], int]:
        query = self.session.query(Diagnosis).filter(Diagnosis.user_id == user_id).order_by(Diagnosis.id.desc())
        total = query.count()
        items = query.offset((page - 1) * page_size).limit(page_size).all()
        return items, total
