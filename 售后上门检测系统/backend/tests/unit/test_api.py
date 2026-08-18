"""API 层端到端测试:鉴权、上传、诊断、知识库、多轮对话。"""
from __future__ import annotations

import io


def register(client, phone: str = "13800000001", name: str = "张工"):
    return client.post(
        "/api/v1/auth/register",
        json={"phone": phone, "code": "123456", "name": name},
    )


def auth_header(resp) -> dict:
    return {"Authorization": f"Bearer {resp.json()['data']['tokens']['access_token']}"}


# ================= 系统 =================
def test_health(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


# ================= 认证 =================
def test_auth_flow(client):
    resp = register(client)
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["user"]["role"] == "engineer"
    headers = auth_header(resp)

    me = client.get("/api/v1/auth/me", headers=headers)
    assert me.status_code == 200
    assert me.json()["data"]["phone"] == "13800000001"

    # 刷新
    refresh = client.post("/api/v1/auth/refresh", json={"refresh_token": data["tokens"]["refresh_token"]})
    assert refresh.status_code == 200
    assert refresh.json()["data"]["access_token"]


def test_auth_requires_token(client):
    assert client.get("/api/v1/auth/me").status_code == 401


def test_auth_wrong_code(client):
    resp = client.post("/api/v1/auth/register", json={"phone": "13800000001", "code": "000000"})
    assert resp.status_code == 401
    assert resp.json()["code"] == 40100


def test_auth_duplicate_register(client):
    assert register(client).status_code == 200
    resp = register(client)
    assert resp.status_code == 409


def test_login_unregistered(client):
    resp = client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"})
    assert resp.status_code == 404


def test_password_login_admin(client):
    """默认管理员账号 admin / 123456(由启动种子自动创建)。"""
    resp = client.post("/api/v1/auth/login/password", json={"username": "admin", "password": "123456"})
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["user"]["role"] == "admin"
    assert data["user"]["username"] == "admin"
    # 携带令牌访问 me
    me = client.get("/api/v1/auth/me", headers=auth_header(resp))
    assert me.status_code == 200
    assert me.json()["data"]["role"] == "admin"


def test_password_login_wrong(client):
    resp = client.post("/api/v1/auth/login/password", json={"username": "admin", "password": "wrong123"})
    assert resp.status_code == 401
    assert resp.json()["code"] == 40100


# ================= 文件上传 =================
def test_upload_requires_auth(client):
    resp = client.post("/api/v1/files/upload", files=[("files", ("a.jpg", io.BytesIO(b"x"), "image/jpeg"))])
    assert resp.status_code == 401


def test_upload_success(client):
    register(client)
    headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    resp = client.post(
        "/api/v1/files/upload",
        headers=headers,
        files=[("files", ("a.jpg", io.BytesIO(b"fakeimage"), "image/jpeg"))],
    )
    assert resp.status_code == 200
    image = resp.json()["data"]["images"][0]
    assert image["url"].startswith("/static/")


def test_upload_invalid_mime(client):
    register(client)
    headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    resp = client.post(
        "/api/v1/files/upload",
        headers=headers,
        files=[("files", ("a.txt", io.BytesIO(b"x"), "text/plain"))],
    )
    assert resp.status_code == 422


# ================= 知识库 =================
def _promote_to_admin(client, phone: str):
    from app.core.database import get_session_factory
    from app.models.user import User

    session = get_session_factory()()
    user = session.query(User).filter(User.phone == phone).one()
    user.role = "admin"
    session.commit()
    session.close()


def test_kb_ingest_requires_admin(client):
    register(client)
    headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    resp = client.post(
        "/api/v1/kb/documents",
        headers=headers,
        json={"title": "手册", "doc_type": "manual", "content": "内容"},
    )
    assert resp.status_code == 403


def test_kb_ingest_search_delete(client):
    register(client, phone="13800000001", name="张工")
    register(client, phone="13800000002", name="管理员")
    _promote_to_admin(client, "13800000002")
    admin_headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000002", "code": "123456"}))
    headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))

    content = "E1|排水故障|清理排水泵过滤网\nF12|进水超时|检查进水阀"
    resp = client.post(
        "/api/v1/kb/documents",
        headers=admin_headers,
        json={"title": "故障码表", "doc_type": "fault_code_table", "content": content, "brand": "XX", "model": "M1"},
    )
    assert resp.status_code == 200
    doc_id = resp.json()["data"]["id"]
    assert resp.json()["data"]["status"] == "ready"

    # 检索
    resp = client.post(
        "/api/v1/kb/search",
        headers=headers,
        json={"query": "排水慢", "fault_code": "E1", "brand": "XX", "model": "M1"},
    )
    assert resp.status_code == 200
    hits = resp.json()["data"]["hits"]
    assert hits and hits[0]["doc_title"] == "故障码对照表 E1"

    # 详情
    detail = client.get(f"/api/v1/kb/documents/{doc_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["data"]["chunk_count"] >= 1

    # 删除
    resp = client.delete(f"/api/v1/kb/documents/{doc_id}", headers=admin_headers)
    assert resp.status_code == 200
    hits = client.post("/api/v1/kb/search", headers=headers, json={"query": "排水慢", "fault_code": "E1"}).json()["data"]["hits"]
    assert all(h["doc_id"] != doc_id for h in hits)


# ================= 诊断 =================
def _upload_image(client, headers) -> int:
    resp = client.post(
        "/api/v1/files/upload",
        headers=headers,
        files=[("files", ("a.jpg", io.BytesIO(b"fakeimage"), "image/jpeg"))],
    )
    return resp.json()["data"]["images"][0]["id"]


def test_diagnose_full_flow(client):
    register(client)
    headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    image_id = _upload_image(client, headers)

    resp = client.post(
        "/api/v1/diagnose",
        headers=headers,
        json={"image_ids": [image_id], "user_input": "洗衣机脱水时报 E1，排水很慢"},
    )
    assert resp.status_code == 200
    data = resp.json()["data"]
    assert data["status"] == "done"
    assert data["fault_code"] == "E1"
    assert data["report"]["fault_summary"] == "排水故障"
    diagnosis_id = data["diagnosis_id"]

    # 查询结果
    detail = client.get(f"/api/v1/diagnose/{diagnosis_id}", headers=headers)
    assert detail.status_code == 200
    assert detail.json()["data"]["diagnosis_id"] == diagnosis_id

    # 诊断记录列表
    listing = client.get("/api/v1/diagnose", headers=headers)
    assert listing.status_code == 200
    assert listing.json()["data"]["total"] >= 1
    assert listing.json()["data"]["items"][0]["diagnosis_id"] == diagnosis_id

    # 反馈
    feedback = client.post(
        f"/api/v1/diagnose/{diagnosis_id}/feedback",
        headers=headers,
        json={"feedback": "helpful"},
    )
    assert feedback.status_code == 200
    assert feedback.json()["data"]["feedback"] == "helpful"

    # 单独 OCR / 识别
    ocr = client.post("/api/v1/diagnose/ocr", headers=headers, json={"image_id": image_id})
    assert ocr.status_code == 200
    assert ocr.json()["data"]["fault_code"] == "E1"
    recog = client.post("/api/v1/diagnose/recognize", headers=headers, json={"image_id": image_id})
    assert recog.status_code == 200
    assert recog.json()["data"]["device_type"] == "洗衣机"


def test_diagnose_foreign_image(client):
    register(client, phone="13800000001")
    register(client, phone="13800000003")
    h1 = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    h2 = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000003", "code": "123456"}))
    image_id = _upload_image(client, h1)
    resp = client.post("/api/v1/diagnose", headers=h2, json={"image_ids": [image_id], "user_input": "x"})
    assert resp.status_code == 404


def test_diagnose_requires_auth(client):
    resp = client.post("/api/v1/diagnose", json={"image_ids": [1], "user_input": "x"})
    assert resp.status_code == 401


# ================= 多轮对话 =================
def test_conversation_flow(client):
    register(client)
    headers = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    create = client.post("/api/v1/conversations", headers=headers, json={"diagnosis_id": None})
    assert create.status_code == 200
    conv_id = create.json()["data"]["id"]

    send = client.post(
        f"/api/v1/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "需要换什么零件？"},
    )
    assert send.status_code == 200
    assert "故障概述" in send.json()["data"]["content"]

    detail = client.get(f"/api/v1/conversations/{conv_id}", headers=headers)
    assert detail.status_code == 200
    assert len(detail.json()["data"]["messages"]) == 2


def test_conversation_ownership(client):
    register(client, phone="13800000001")
    register(client, phone="13800000003")
    h1 = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000001", "code": "123456"}))
    h2 = auth_header(client.post("/api/v1/auth/login", json={"phone": "13800000003", "code": "123456"}))
    conv_id = client.post("/api/v1/conversations", headers=h1, json={}).json()["data"]["id"]
    resp = client.get(f"/api/v1/conversations/{conv_id}", headers=h2)
    assert resp.status_code == 404
