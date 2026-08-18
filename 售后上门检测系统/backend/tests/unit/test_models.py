"""模型层单元测试:建表与基本 CRUD。"""
from __future__ import annotations

from app.models import (
    Base,
    Case,
    Conversation,
    Diagnosis,
    FaultCode,
    Image,
    KBDocument,
    KBChunk,
    Message,
    User,
    WorkOrder,
)


def test_all_tables_registered():
    tables = set(Base.metadata.tables.keys())
    for name in (
        "users",
        "images",
        "diagnoses",
        "diagnosis_images",
        "kb_documents",
        "kb_chunks",
        "fault_codes",
        "conversations",
        "messages",
        "work_orders",
        "cases",
    ):
        assert name in tables, f"缺少表 {name}"


def test_user_roundtrip(db):
    user = User(phone="13800000001", username="zhang", name="张工", role="engineer", password_hash="x")
    db.add(user)
    db.commit()
    fetched = db.get(User, user.id)
    assert fetched.phone == "13800000001"
    assert fetched.username == "zhang"
    assert fetched.role == "engineer"
    assert fetched.created_at is not None


def test_image_roundtrip(db, make_user):
    user = make_user()
    img = Image(
        url="/static/images/1/a.jpg",
        object_key="images/1/a.jpg",
        file_name="a.jpg",
        size_bytes=10,
        mime_type="image/jpeg",
        checksum="abc",
        created_by=user.id,
    )
    db.add(img)
    db.commit()
    assert db.get(Image, img.id).object_key == "images/1/a.jpg"


def test_diagnosis_with_images_and_json(db, make_user, make_image):
    user = make_user()
    img1 = make_image(user_id=user.id, content=b"aaa")
    img2 = make_image(user_id=user.id, content=b"bbb")
    diag = Diagnosis(user_id=user.id, status="done", report={"fault_summary": "排水故障"})
    db.add(diag)
    db.commit()
    diag.images.append(img1)
    diag.images.append(img2)
    db.commit()
    fetched = db.get(Diagnosis, diag.id)
    assert len(fetched.images) == 2
    assert fetched.report["fault_summary"] == "排水故障"


def test_knowledge_roundtrip(db):
    doc = KBDocument(title="手册", doc_type="manual", status="ready", chunk_count=1)
    db.add(doc)
    db.commit()
    chunk = KBChunk(doc_id=doc.id, chunk_index=0, content="内容", meta={"doc_id": doc.id})
    db.add(chunk)
    db.commit()
    assert db.get(KBDocument, doc.id).chunk_count == 1
    assert db.get(KBChunk, chunk.id).meta["doc_id"] == doc.id

    fc = FaultCode(code="E1", brand="XX", model="M1", description="排水故障", solution="清理")
    db.add(fc)
    db.commit()
    assert db.query(FaultCode).filter_by(code="E1").one().solution == "清理"


def test_conversation_roundtrip(db, make_user):
    user = make_user()
    conv = Conversation(user_id=user.id)
    db.add(conv)
    db.commit()
    msg = Message(conversation_id=conv.id, role="user", content="你好")
    db.add(msg)
    db.commit()
    assert db.query(Message).filter_by(conversation_id=conv.id).count() == 1


def test_work_order_and_case_roundtrip(db, make_user):
    user = make_user()
    wo = WorkOrder(order_no="WO-001", user_id=user.id, status="pending")
    db.add(wo)
    db.commit()
    case = Case(title="案例", author_id=user.id, work_order_id=wo.id)
    db.add(case)
    db.commit()
    assert db.get(Case, case.id).work_order_id == wo.id
