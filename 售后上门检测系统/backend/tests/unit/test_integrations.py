"""集成层单元测试:Mock 与内存实现。"""
from __future__ import annotations

import json

import pytest

from app.core.exceptions import ExternalServiceError
from app.integrations.embedding import MockEmbedder
from app.integrations.llm import LLMMessage, MockLLMClient, OpenAICompatLLMClient
from app.integrations.ocr import MockOCRProvider, MultimodalOCRProvider, OCRLine
from app.integrations.recognize import MockRecognizer, MultimodalRecognizer
from app.integrations.sms import InMemorySmsCodeStore
from app.integrations.storage import LocalStorage
from app.integrations.vector_store import InMemoryVectorStore, VectorRecord


# ---------- LLM ----------
async def test_mock_llm_default():
    llm = MockLLMClient()
    result = await llm.chat([LLMMessage(role="user", content="hi")], json_mode=True)
    assert json.loads(result)["fault_summary"]
    assert len(llm.calls) == 1
    assert llm.calls[0][1] is True


async def test_mock_llm_queue():
    llm = MockLLMClient(responses=["a", "b"])
    assert await llm.chat([]) == "a"
    assert await llm.chat([]) == "b"
    assert await llm.chat([]) == llm.default_response  # 队列耗尽回落默认


def test_openai_payload():
    client = OpenAICompatLLMClient(base_url="https://x/v1", api_key="k", model="m")
    payload = client._payload([LLMMessage(role="user", content="你好")], json_mode=True, temperature=0.2, max_tokens=100)
    assert payload["model"] == "m"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["messages"][0]["role"] == "user"
    plain = client._payload([], json_mode=False, temperature=0.2, max_tokens=100)
    assert "response_format" not in plain


# ---------- OCR ----------
async def test_mock_ocr():
    provider = MockOCRProvider(text="E1")
    raw = await provider.recognize(b"x", "image/jpeg")
    assert raw.text == "E1"
    assert raw.lines[0].confidence == 0.95


async def test_multimodal_ocr_ok():
    llm = MockLLMClient(default_response=json.dumps({"lines": [{"text": "E1", "confidence": 0.9, "bbox": [1, 2, 3, 4]}]}))
    provider = MultimodalOCRProvider(llm)
    raw = await provider.recognize(b"img", "image/jpeg")
    assert raw.text == "E1"
    assert raw.lines[0].confidence == 0.9


async def test_multimodal_ocr_bad_json():
    llm = MockLLMClient(default_response="not-json")
    provider = MultimodalOCRProvider(llm)
    with pytest.raises(ExternalServiceError):
        await provider.recognize(b"img", "image/jpeg")


# ---------- 识别 ----------
async def test_mock_recognizer():
    raw = await MockRecognizer().recognize(b"x", "image/jpeg")
    assert raw.device_type == "洗衣机"
    assert raw.parts[0].name == "排水泵"


async def test_multimodal_recognizer_ok():
    llm = MockLLMClient(default_response=json.dumps({"device_type": "冰箱", "brand": "B", "model": "M", "parts": [{"name": "压缩机", "confidence": 0.8}]}))
    raw = await MultimodalRecognizer(llm).recognize(b"img", "image/jpeg")
    assert raw.device_type == "冰箱"
    assert raw.parts[0].name == "压缩机"


# ---------- Embedding ----------
def test_mock_embedder_deterministic():
    emb = MockEmbedder(dim=64)
    a = emb.embed_one("排水泵堵塞")
    b = emb.embed_one("排水泵堵塞")
    c = emb.embed_one("进水阀故障")
    assert a == b
    assert a != c
    assert len(a) == 64
    assert abs(sum(v * v for v in a) - 1.0) < 1e-6  # 归一化


# ---------- 向量库 ----------
def test_in_memory_vector_store():
    store = InMemoryVectorStore()
    store.upsert(
        [
            VectorRecord(id="c1", vector=[1.0, 0.0], payload={"doc_id": 1, "brand": "XX"}),
            VectorRecord(id="c2", vector=[0.0, 1.0], payload={"doc_id": 2, "brand": "YY"}),
        ]
    )
    hits = store.search([1.0, 0.0], top_k=5)
    assert hits[0].id == "c1"

    filtered = store.search([1.0, 0.0], top_k=5, filter={"brand": "YY"})
    assert [h.id for h in filtered] == ["c2"]

    store.delete_by_ids(["c1"])
    assert store.search([1.0, 0.0])[0].id == "c2"
    store.clear()
    assert store.search([1.0, 0.0]) == []


# ---------- 存储 ----------
def test_local_storage(tmp_path):
    storage = LocalStorage(tmp_path)
    url = storage.save("images/1/a.jpg", b"data", "image/jpeg")
    assert url == f"/static/images/1/a.jpg"
    assert storage.read("images/1/a.jpg") == b"data"
    storage.delete("images/1/a.jpg")
    with pytest.raises(Exception):
        storage.read("images/1/a.jpg")


def test_local_storage_path_traversal(tmp_path):
    storage = LocalStorage(tmp_path)
    with pytest.raises(ValueError):
        storage.save("../../evil.txt", b"x", "text/plain")


# ---------- 短信 ----------
def test_sms_store():
    store = InMemorySmsCodeStore()
    code = store.generate("13800000001")
    assert len(code) == 6
    assert store.verify("13800000001", code) is True
    assert store.verify("13800000001", code) is False  # 一次性


def test_sms_store_wrong_code():
    store = InMemorySmsCodeStore()
    store.generate("13800000001")
    assert store.verify("13800000001", "000000") is False
