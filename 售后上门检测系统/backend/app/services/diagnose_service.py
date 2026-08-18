"""诊断服务:编排「图片读取 → OCR + 多模态识别(并行) → Agent 诊断 → 落库」。"""
from __future__ import annotations

import asyncio
from logging import Logger

from app.agent.graph import build_diagnosis_graph
from app.agent.nodes import NodeContext
from app.core.config import Settings
from app.core.exceptions import ExternalServiceError, NotFoundError, ValidationFailedError
from app.core.logging import get_logger
from app.integrations.llm import LLMClient
from app.integrations.storage import ObjectStorage
from app.models.diagnosis import Diagnosis
from app.models.user import User
from app.repositories.diagnosis_repo import DiagnosisRepository
from app.repositories.image_repo import ImageRepository
from app.services.ocr_service import OCRService
from app.services.rag_service import RAGService
from app.services.recognize_service import RecognizeService

logger = get_logger(__name__)


class DiagnoseService:
    def __init__(
        self,
        settings: Settings,
        diagnosis_repo: DiagnosisRepository,
        image_repo: ImageRepository,
        storage: ObjectStorage,
        ocr_service: OCRService,
        recognize_service: RecognizeService,
        rag_service: RAGService,
        llm: LLMClient,
    ) -> None:
        self._settings = settings
        self._diagnoses = diagnosis_repo
        self._images = image_repo
        self._storage = storage
        self._ocr = ocr_service
        self._recognize = recognize_service
        self._rag = rag_service
        self._llm = llm

    async def _load_images(self, user: User, image_ids: list[int]):
        if len(image_ids) > self._settings.max_images_per_diagnose:
            raise ValidationFailedError(f"单次诊断最多 {self._settings.max_images_per_diagnose} 张图片")
        images = self._images.get_owned_many(image_ids, user.id)
        if len(images) != len(set(image_ids)):
            raise NotFoundError("部分图片不存在或无权限访问")
        return images

    async def _recognize_images(self, images) -> tuple[dict, dict]:
        """并行执行 OCR 与多模态识别,并合并多图结果。"""
        async def run_one(image) -> tuple[dict, dict]:
            data = self._storage.read(image.object_key)
            ocr_task = self._ocr.recognize(data, image.mime_type)
            recog_task = self._recognize.recognize(data, image.mime_type)
            ocr_result, recog_result = await asyncio.gather(ocr_task, recog_task)
            return ocr_result, recog_result

        results = await asyncio.gather(*(run_one(img) for img in images))
        # 合并 OCR:文本拼接、取最高置信度
        raw_text = "\n".join(r[0]["raw_text"] for r in results if r[0]["raw_text"])
        fault_codes: list[str] = []
        for ocr in (r[0] for r in results):
            for code in [ocr["fault_code"], *ocr["candidates"]]:
                if code and code not in fault_codes:
                    fault_codes.append(code)
        confidence = max((r[0]["confidence"] for r in results), default=0.0)
        ocr_result = {
            "raw_text": raw_text,
            "fault_code": fault_codes[0] if fault_codes else None,
            "candidates": fault_codes[1:],
            "confidence": confidence,
            "lines": [line for r in results for line in r[0]["lines"]],
        }
        # 合并识别:取第一个有 device_type 的结果
        recog_result = next((r[1] for r in results if r[1].get("device_type")), {"device_type": None, "brand": None, "model": None, "parts": []})
        return ocr_result, recog_result

    async def create_diagnosis(self, user: User, image_ids: list[int], user_input: str) -> Diagnosis:
        images = await self._load_images(user, image_ids)
        diagnosis = self._diagnoses.create(user_id=user.id, status="running")
        self._diagnoses.attach_images(diagnosis, [img.id for img in images])
        logger.info("诊断开始: id=%s user=%s images=%s", diagnosis.id, user.id, len(images))

        try:
            ocr_result, recog_result = await self._recognize_images(images)
            ctx = NodeContext(rag_service=self._rag, llm=self._llm, settings=self._settings, logger=logger)
            graph = build_diagnosis_graph(ctx)
            state = {
                "user_id": user.id,
                "image_urls": [img.url for img in images],
                "user_input": user_input,
                "ocr_result": ocr_result,
                "recognition": recog_result,
                "fault_code": ocr_result.get("fault_code"),
                "kb_contexts": [],
                "missing_info": [],
            }
            result = await graph.ainvoke(state)
            report = result.get("report")
            self._diagnoses.update_result(
                diagnosis,
                status="done",
                fault_code=ocr_result.get("fault_code"),
                ocr_result=ocr_result,
                recognition_result=recog_result,
                report=report,
            )
            logger.info("诊断完成: id=%s fault_code=%s", diagnosis.id, ocr_result.get("fault_code"))
            return diagnosis
        except Exception as exc:
            self._diagnoses.update_result(
                diagnosis, status="failed", error_message=str(exc)
            )
            logger.exception("诊断失败: id=%s", diagnosis.id)
            if isinstance(exc, ExternalServiceError):
                raise
            raise ExternalServiceError(f"诊断失败: {exc}") from exc

    def get_diagnosis(self, user: User, diagnosis_id: int) -> Diagnosis:
        diagnosis = self._diagnoses.get_owned(diagnosis_id, user.id)
        if not diagnosis:
            raise NotFoundError("诊断记录不存在")
        return diagnosis

    def list(self, user: User, *, page: int = 1, page_size: int = 20) -> tuple[list[Diagnosis], int]:
        return self._diagnoses.list_by_user(user.id, page=page, page_size=page_size)

    def set_feedback(self, user: User, diagnosis_id: int, feedback: str) -> Diagnosis:
        diagnosis = self.get_diagnosis(user, diagnosis_id)
        return self._diagnoses.set_feedback(diagnosis, feedback)
