"""仓库层单元测试。"""
from __future__ import annotations

import pytest

from app.models.diagnosis import Diagnosis
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.diagnosis_repo import DiagnosisRepository
from app.repositories.image_repo import ImageRepository
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.user_repo import UserRepository


def test_user_repo(db, make_user):
    user = make_user(phone="13900000000", name="小李")
    user.username = "xiaoli"
    db.commit()
    repo = UserRepository(db)
    assert repo.get_by_phone("13900000000").id == user.id
    assert repo.get_by_phone("nobody") is None
    assert repo.get_by_username("xiaoli").id == user.id
    assert repo.get_by_username("nobody") is None
    assert repo.get_by_id(user.id).name == "小李"


def test_image_repo_ownership(db, make_user, make_image):
    u1 = make_user(phone="13800000001")
    u2 = make_user(phone="13800000003")
    img = make_image(user_id=u1.id)
    repo = ImageRepository(db)
    assert repo.get_owned(img.id, u1.id) is not None
    assert repo.get_owned(img.id, u2.id) is None
    many = repo.get_owned_many([img.id, 9999], u1.id)
    assert [m.id for m in many] == [img.id]


def test_diagnosis_repo(db, make_user, make_image):
    user = make_user()
    img = make_image(user_id=user.id)
    repo = DiagnosisRepository(db)
    diag = repo.create(user_id=user.id)
    repo.attach_images(diag, [img.id])
    repo.update_result(diag, status="done", fault_code="E1", ocr_result={"fault_code": "E1"}, report={"fault_summary": "x"})
    db.commit()

    fetched = repo.get_owned(diag.id, user.id)
    assert fetched.status == "done"
    assert fetched.fault_code == "E1"
    assert len(fetched.images) == 1

    repo.set_feedback(diag, "helpful")
    db.commit()
    assert repo.get_owned(diag.id, user.id).feedback == "helpful"

    items, total = repo.list_by_user(user.id)
    assert total == 1 and items[0].id == diag.id


def test_knowledge_repo(db):
    repo = KnowledgeRepository(db)
    doc = repo.create_document(title="手册A", doc_type="manual")
    chunks = repo.add_chunks(doc.id, [(0, "c0", {"doc_id": doc.id}), (1, "c1", {"doc_id": doc.id})])
    repo.set_document_status(doc, "ready", chunk_count=len(chunks))
    db.commit()

    assert repo.get_document(doc.id).status == "ready"
    assert [c.chunk_index for c in repo.list_chunks_by_doc(doc.id)] == [0, 1]

    # 故障码 upsert(新建 + 更新)
    fc1 = repo.upsert_fault_code(code="E1", brand="XX", model="M1", description="d1", solution="s1", doc_id=doc.id)
    db.commit()
    fc2 = repo.upsert_fault_code(code="E1", brand="XX", model="M1", description="d2", solution="s2", doc_id=doc.id)
    db.commit()
    assert fc1.id == fc2.id
    found = repo.get_fault_code("E1", brand="XX", model="M1")
    assert found is not None and found.solution == "s2"

    # 删除文档级联分块
    repo.delete_chunks_by_doc(doc.id)
    repo.delete_document(doc)
    db.commit()
    assert repo.get_document(doc.id) is None
    assert repo.list_chunks_by_doc(doc.id) == []


def test_conversation_repo(db, make_user):
    user = make_user()
    repo = ConversationRepository(db)
    conv = repo.create(user_id=user.id)
    repo.add_message(conv.id, role="user", content="hi")
    repo.add_message(conv.id, role="assistant", content="hello")
    db.commit()

    assert repo.get_owned(conv.id, user.id).status == "active"
    assert [m.role for m in repo.list_messages(conv.id)] == ["user", "assistant"]
    items, total = repo.list_by_user(user.id)
    assert total == 1
