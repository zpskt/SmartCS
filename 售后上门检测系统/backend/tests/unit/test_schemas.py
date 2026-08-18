"""校验层单元测试。"""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas.auth import LoginRequest, RegisterRequest
from app.schemas.common import ApiResponse, Page, fail, ok
from app.schemas.conversation import MessageOut
from app.schemas.diagnose import DiagnosisReportOut, DiagnoseRequest
from app.schemas.kb import SearchRequest


def test_ok_and_fail():
    assert ok(data=1).code == 0
    assert fail(40100, "未认证").code == 40100
    resp = ApiResponse[int](code=0, data=3)
    assert resp.data == 3


def test_page_generic():
    page = Page[int](items=[1, 2], total=2, page=1, page_size=20)
    assert page.total == 2


def test_phone_validation():
    RegisterRequest(phone="13800000001", code="123456")
    with pytest.raises(ValidationError):
        RegisterRequest(phone="123", code="123456")
    with pytest.raises(ValidationError):
        LoginRequest(phone="13800000001", code="1")


def test_diagnose_request_bounds():
    with pytest.raises(ValidationError):
        DiagnoseRequest(image_ids=[])
    with pytest.raises(ValidationError):
        DiagnoseRequest(image_ids=list(range(10)))


def test_report_defaults():
    report = DiagnosisReportOut.model_validate({})
    assert report.confidence == "medium"
    assert report.steps == []
    assert report.disclaimer


def test_search_topk_bounds():
    SearchRequest(query="排水")
    with pytest.raises(ValidationError):
        SearchRequest(query="排水", top_k=21)


def test_message_out_from_attributes():
    class _Msg:
        id = 1
        role = "user"
        content = "hi"
        created_at = None

    out = MessageOut.model_validate(_Msg())
    assert out.id == 1
