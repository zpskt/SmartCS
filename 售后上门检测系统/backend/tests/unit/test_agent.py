"""Agent 层单元测试:Prompt、节点、工具与 LangGraph 图。"""
from __future__ import annotations

import pytest

from app.agent.graph import build_diagnosis_graph
from app.agent.nodes import NodeContext, create_nodes
from app.agent.prompts import render_system_prompt, render_user_prompt, report_to_text
from app.agent.tools import search_kb
from app.core.exceptions import ExternalServiceError
from app.integrations.llm import MockLLMClient

from tests.conftest import build_rag_service


def make_ctx(rag_service, settings, llm=None):
    return NodeContext(rag_service=rag_service, llm=llm or MockLLMClient(), settings=settings)


# ================= Prompts =================
def test_render_user_prompt(settings):
    text = render_user_prompt({"ocr_result": {"fault_code": "E1"}, "user_input": "排水慢"})
    assert "E1" in text
    assert "排水慢" in text


def test_render_system_prompt():
    assert "维修方案" in render_system_prompt()


def test_report_to_text():
    text = report_to_text({"fault_summary": "排水故障", "steps": [{"step": 1, "action": "断电"}]})
    assert "排水故障" in text
    assert "1. 断电" in text


# ================= 节点 =================
def test_parse_input_extracts_fault_code(rag_service, settings):
    nodes = create_nodes(make_ctx(rag_service, settings))
    update = nodes["parse_input"]({"ocr_result": {"fault_code": "E1"}})
    assert update["fault_code"] == "E1"


def test_check_info_missing(rag_service, settings):
    nodes = create_nodes(make_ctx(rag_service, settings))
    update = nodes["check_info"]({})
    assert update["missing_info"]


def test_check_info_sufficient(rag_service, settings):
    nodes = create_nodes(make_ctx(rag_service, settings))
    update = nodes["check_info"]({"fault_code": "E1"})
    assert update["missing_info"] == []


def test_ask_user_report(rag_service, settings):
    nodes = create_nodes(make_ctx(rag_service, settings))
    report = nodes["ask_user"]({"missing_info": ["请补充型号"]})["report"]
    assert report["questions"] == ["请补充型号"]
    assert report["confidence"] == "unknown"


def test_retrieve_kb(rag_service, settings):
    rag_service.ingest_document(title="手册", doc_type="manual", content="第一章\n\n排水泵检修步骤。", brand="XX")
    nodes = create_nodes(make_ctx(rag_service, settings))
    update = nodes["retrieve_kb"]({"user_input": "排水泵", "fault_code": None, "recognition": {"brand": "XX"}})
    assert update["kb_contexts"]


async def test_generate_report_ok(rag_service, settings):
    llm = MockLLMClient()
    nodes = create_nodes(make_ctx(rag_service, settings, llm=llm))
    report = await nodes["generate_report"]({"ocr_result": {"fault_code": "E1"}, "kb_contexts": [], "user_input": "x"})
    assert report["report"]["fault_summary"] == "排水故障"
    assert len(llm.calls) == 1 and llm.calls[0][1] is True  # json_mode


async def test_generate_report_bad_json(rag_service, settings):
    llm = MockLLMClient(default_response="not json")
    nodes = create_nodes(make_ctx(rag_service, settings, llm=llm))
    with pytest.raises(ExternalServiceError):
        await nodes["generate_report"]({"user_input": "x"})


def test_format_output_defaults(rag_service, settings):
    nodes = create_nodes(make_ctx(rag_service, settings))
    report = nodes["format_output"]({"report": {"fault_summary": "x"}})["report"]
    assert report["fault_summary"] == "x"
    assert report["steps"] == []
    assert report["confidence"] == "unknown"


# ================= 工具 =================
def test_search_kb_tool(rag_service, settings):
    rag_service.ingest_document(title="手册", doc_type="manual", content="排水泵检修步骤。")
    hits = search_kb(rag_service, query="排水泵")
    assert isinstance(hits, list)
    assert hits[0]["doc_title"] == "手册"


def test_search_kb_tool_failure(settings):
    class FailingRag:
        def search(self, **kwargs):
            raise RuntimeError("db down")

    assert search_kb(FailingRag(), query="x") == []


# ================= 图 =================
async def test_graph_full_diagnosis(rag_service, settings):
    rag_service.ingest_document(title="故障码表", doc_type="fault_code_table", content="E1|排水故障|清理排水泵", brand="XX", model="M1")
    graph = build_diagnosis_graph(make_ctx(rag_service, settings))
    result = await graph.ainvoke(
        {
            "user_id": 1,
            "image_urls": ["/static/a.jpg"],
            "user_input": "洗衣机排水慢",
            "ocr_result": {"fault_code": "E1", "raw_text": "E1"},
            "recognition": {"device_type": "洗衣机", "brand": "XX", "model": "M1"},
            "fault_code": "E1",
            "kb_contexts": [],
            "missing_info": [],
        }
    )
    report = result["report"]
    assert report["fault_summary"] == "排水故障"
    assert report["steps"]


async def test_graph_missing_info_asks(rag_service, settings):
    graph = build_diagnosis_graph(make_ctx(rag_service, settings))
    result = await graph.ainvoke({"user_id": 1, "image_urls": [], "user_input": "", "ocr_result": None, "recognition": None})
    assert result["report"]["questions"]
    assert result["report"]["confidence"] == "unknown"
