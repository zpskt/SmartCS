# AI 售后维修智能体系统 — 后端 (Field Service AI Agent)

基于《AI 售后维修智能体系统需求文档 / 设计文档 V1.0》实现的后端服务骨架。

## 功能范围(V1.0 MVP)

- 用户认证:手机号验证码注册 / 登录 / **账号密码登录(默认 admin / 123456)** / 刷新 Token(JWT)
- 启动时自动创建默认管理员账号 `admin / 123456`(可通过 `SEED_ADMIN_*` 配置)
- 图片上传:校验、本地存储、元数据落库
- OCR 报错码识别 + 多模态零件 / 型号识别(可单独调用)
- RAG 知识库:文档入库(分块 + 向量化 + 故障码表解析)、混合检索(故障码精确命中置顶)
- AI 诊断:LangGraph 编排「识别 → 信息判断 → 检索 → 生成报告 → 结构化输出」
- 多轮对话:会话创建、消息发送(复用诊断图)
- 统一响应 `{code, message, data}`、请求 ID 全链路日志、统一异常处理

## 技术栈

FastAPI · SQLAlchemy 2 · Pydantic v2 · LangGraph · httpx · numpy · pytest

## 目录结构

```text
backend/
├── app/
│   ├── main.py            # 应用入口(lifespan / 中间件 / 异常处理)
│   ├── core/              # 配置、日志、安全、异常、数据库
│   ├── api/               # 路由 + 依赖注入(api/deps.py)
│   │   └── v1/            # auth / files / diagnose / kb / conversations
│   ├── schemas/           # Pydantic 请求/响应模型
│   ├── models/            # SQLAlchemy ORM(users/images/diagnoses/kb/...)
│   ├── repositories/      # 数据访问层
│   ├── services/          # 业务逻辑(auth/file/ocr/recognize/rag/diagnose/conversation)
│   ├── agent/             # LangGraph 状态图、节点、Prompt、工具
│   └── integrations/      # LLM / OCR / 识别 / Embedding / 向量库 / 存储 / 短信(协议 + Mock)
├── worker/tasks.py        # 轻量后台任务队列(生产可替换 Celery/Dramatiq)
├── tests/                 # 各模块单元测试 + API 端到端测试
├── pyproject.toml
├── .env.example
└── docker-compose.yml
```

## 快速开始

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"

cp .env.example .env      # 按需修改
uvicorn app.main:app --reload --port 8000
```

- 接口文档(自动生成):<http://localhost:8000/docs>
- 健康检查:<http://localhost:8000/health>

### 使用已装好依赖的 conda 环境(本机示例)

```bash
conda activate smart-cs   # 已含 fastapi/sqlalchemy/langgraph 等
cd backend
python -m pytest -q       # 运行全部测试
```

## 配置说明(env)

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./data/dev.db` | 开发默认 SQLite;生产切换 PostgreSQL |
| `STORAGE_BACKEND` / `STORAGE_DIR` | `local` / `./data/storage` | 对象存储,生产可扩展 S3/OSS |
| `LLM_API_KEY` | 空 | **为空时自动使用 Mock**(OCR/识别/诊断全部离线可跑) |
| `LLM_BASE_URL` / `LLM_MODEL` | OpenAI 兼容 | 配置后自动切换真实大模型 |
| `KB_CHUNK_SIZE` / `KB_CHUNK_OVERLAP` | 512 / 64 | 知识库分块参数 |
| `JWT_SECRET` | dev 值 | 生产必须修改 |
| `SMS_MOCK_CODE` | `123456` | 非生产环境的验证码 |
| `SEED_ADMIN_ENABLED` / `SEED_ADMIN_USERNAME` / `SEED_ADMIN_PASSWORD` | true / admin / 123456 | 启动自动创建管理员,生产请关闭或改密 |

## 运行测试

```bash
cd backend
python -m pytest -q              # 全部测试
python -m pytest tests/unit/     # 单元测试
python -m pytest tests/unit/test_api.py -q   # API 端到端
```

测试覆盖:配置 / 安全 / 模型 / 校验 / 仓库 / 集成(Mock)/ 服务 / Agent / Worker / API,每个模块均有独立测试文件。

## 架构要点(便于排查)

- **依赖注入**:`app/api/deps.py` 集中组装服务;全局单例(LLM、向量库、存储等)挂在 `app.state`,测试中可直接替换。
- **协议编程**:`app/integrations/*` 全部面向 Protocol,`Mock*` 实现保证离线测试确定性。
- **全链路日志**:每个请求生成 `X-Request-Id`,日志自动携带 `request_id / method / path / status / duration`。
- **统一错误码**:业务异常统一 `{code, message, data}`,错误码见 `app/core/exceptions.py`。

## 前端

配套管理后台位于 [`../frontend`](../frontend)(Vite + React + TypeScript + Ant Design):

```bash
cd ../frontend
npm install
npm run dev        # http://localhost:5173,已代理 /api 与 /static 到后端 :8000
npm run build      # 产物输出 dist/
```

## 生产化建议(后续迭代)

- 数据库:PostgreSQL + Alembic 迁移;向量库:Qdrant/Milvus(实现同一 `VectorStore` 协议);
- 对象存储:阿里云 OSS / MinIO;短信:对接真实短信服务(实现 `SmsCodeStore` 协议);
- 异步任务:Worker 替换为 Celery/Dramatiq;大模型调用增加缓存与多厂商降级;
- 安全:HTTPS、限流、敏感图片脱敏、审计日志。
