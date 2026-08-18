# AI 售后维修智能体系统(Field Service AI Agent)

面向工程师的 AI 智能维修助手:拍照诊断、OCR 报错码识别、多模态零件识别、RAG 知识库检索、AI 诊断输出维修方案,并支持多轮对话引导维修。配套 Web 管理后台。

> 文档版本:V1.0 · 更新日期:2026-08-19
>
> 详细需求与设计见 [`docs/`](docs/):[需求文档](docs/AI售后维修智能体系统需求文档V1.0.md) · [设计文档](docs/AI售后维修智能体系统设计文档V1.0.md)

---

## 1. 项目简介

### 背景

传统售后维修依赖工程师个人经验与纸质手册,存在新人上手慢、故障码种类多、历史案例利用率低、现场诊断效率低等问题。

### 目标

打造面向工程师的 AI 智能维修助手,实现 **拍照诊断、知识库查询、引导维修、输出方案** 四大能力,沉淀企业维修知识资产,缩短新人培养周期,提升一次修复率。

### MVP 功能(V1.0)

| 能力 | 说明 |
| --- | --- |
| 上传现场图片 | 拍照/相册上传,支持多张(≤9),本地/对象存储 |
| OCR 报错码识别 | 识别屏幕/铭牌/标签中的故障码,支持人工确认 |
| 多模态识别零件 | 识别设备类型、品牌、型号与关键零件 |
| RAG 知识库检索 | 维修手册/故障码表/案例入库,语义检索 + 故障码精确命中 |
| AI 诊断输出方案 | LangGraph 编排,输出现象、原因、步骤、零件、参考资料 |
| 多轮对话(V1.1 基础) | 会话管理,多轮追问引导排查 |
| 账号权限 | 验证码登录 + 账号密码登录,工程师 / 管理员角色 |

### 技术栈

- **后端**:FastAPI · SQLAlchemy 2 · Pydantic v2 · LangGraph · httpx · numpy
- **前端**:Vite · React 18 · TypeScript · Ant Design 5 · React Router · Axios
- **数据/存储**:SQLite(开发默认)/ PostgreSQL · 内存向量库(开发)/ Qdrant · 本地存储 / OSS / MinIO
- **模型**:OpenAI 兼容大模型接口(多模态/文本/Embedding);未配置 API Key 时自动使用 Mock,可离线演示

---

## 2. 目录结构

```text
售后上门检测系统/
├── README.md                    # 本文件
├── docs/                        # 需求文档 / 设计文档
│   ├── AI售后维修智能体系统需求文档V1.0.md
│   └── AI售后维修智能体系统设计文档V1.0.md
├── backend/                     # 后端服务(FastAPI)
│   ├── app/
│   │   ├── main.py              # 应用入口(启动/中间件/异常处理/种子账号)
│   │   ├── core/                # 配置、日志、安全、异常、数据库、种子账号
│   │   ├── api/                 # 路由 + 依赖注入
│   │   │   └── v1/              # auth / files / diagnose / kb / conversations
│   │   ├── schemas/             # Pydantic 请求/响应模型
│   │   ├── models/              # SQLAlchemy ORM(users/images/diagnoses/kb/...)
│   │   ├── repositories/        # 数据访问层
│   │   ├── services/            # 业务逻辑
│   │   ├── agent/               # LangGraph 状态图、节点、Prompt、工具
│   │   └── integrations/        # LLM / OCR / 识别 / Embedding / 向量库 / 存储 / 短信
│   ├── worker/                  # 轻量后台任务队列
│   ├── tests/                   # 单元测试 + API 端到端测试(103 个)
│   ├── pyproject.toml           # 依赖与项目元数据
│   ├── .env.example             # 环境变量示例
│   ├── Dockerfile               # 后端镜像
│   └── docker-compose.yml       # PG + Redis + Qdrant + MinIO + 后端
└── frontend/                    # 管理后台前端(Vite + React + AntD)
    ├── src/
    │   ├── api/                 # axios 封装与各业务接口
    │   ├── auth/                # 登录态上下文 + 路由守卫
    │   ├── components/          # 布局、诊断报告组件
    │   ├── pages/               # 登录/诊断/知识库/记录/对话/关于
    │   ├── types.ts             # 与后端对齐的类型
    │   ├── App.tsx              # 路由
    │   └── main.tsx             # 入口
    ├── vite.config.ts           # 开发代理(/api、/static → :8000)
    └── package.json
```

---

## 3. 模块说明

### 3.1 后端模块

| 模块 | 职责 | 关键文件 |
| --- | --- | --- |
| core | 配置、结构化日志(请求 ID 全链路)、JWT/密码、统一异常、数据库会话、默认管理员种子 | `app/core/*` |
| models | ORM 模型:用户、图片、诊断、知识库文档/分块/故障码、会话/消息、工单、案例 | `app/models/*` |
| repositories | 数据访问层,服务层不直接接触 ORM | `app/repositories/*` |
| services | 业务编排:认证、文件、OCR、识别、RAG、诊断、对话 | `app/services/*` |
| agent | LangGraph 诊断图:`parse → check → ask/retrieve → generate → format` | `app/agent/*` |
| integrations | 外部依赖协议 + Mock:LLM、OCR、识别、Embedding、向量库、存储、短信 | `app/integrations/*` |
| api | 路由与依赖注入(`deps.py` 集中组装服务) | `app/api/*` |
| worker | 轻量后台任务队列(生产可替换 Celery/Dramatiq) | `worker/tasks.py` |
| tests | 各模块单元测试 + API 端到端测试 | `tests/*` |

### 3.2 前端模块

| 模块 | 职责 | 关键文件 |
| --- | --- | --- |
| api | axios 实例(统一响应解包/Token 注入/401 跳转)与各业务接口 | `src/api/*` |
| auth | 登录态管理、路由守卫 | `src/auth/*` |
| components | 后台布局、诊断报告展示组件 | `src/components/*` |
| pages | 登录、拍照诊断、知识库、诊断记录、多轮对话、关于 | `src/pages/*` |
| types | 与后端 schemas 对齐的 TypeScript 类型 | `src/types.ts` |

---

## 4. 环境要求

| 依赖 | 版本要求 |
| --- | --- |
| Python | ≥ 3.10(本项目验证于 3.10) |
| Node.js | ≥ 18(本项目验证于 24) |
| npm | ≥ 9 |

> 若本机已配置 conda 环境 `smart-cs`(已含 fastapi/sqlalchemy/langgraph 等),可直接使用;否则按下方创建虚拟环境。

---

## 5. 启动命令

### 5.1 后端

```bash
# 进入后端目录
cd backend

# 方式 A:使用已装好依赖的 conda 环境(本机推荐)
conda activate smart-cs

# 方式 B:创建虚拟环境并安装依赖
# python -m venv .venv && source .venv/bin/activate
# pip install -e ".[dev]"

# 复制配置(可选,默认值可直接运行)
# cp .env.example .env

# 启动服务(默认 :8000)
uvicorn app.main:app --reload --port 8000
```

启动后:

- 健康检查:http://localhost:8000/health
- 接口文档(Swagger):http://localhost:8000/docs
- 启动时自动创建默认管理员账号(幂等):**admin / 123456**

### 5.2 前端

```bash
# 进入前端目录
cd frontend

# 安装依赖(首次)
npm install

# 启动开发服务器(:5173,已代理 /api 与 /static 到后端 :8000)
npm run dev
```

启动后打开 **http://localhost:5173**,使用默认账号登录:

| 账号 | 密码 | 角色 |
| --- | --- | --- |
| admin | 123456 | 管理员(可入库/删除知识库文档) |

### 5.3 生产构建(可选)

```bash
# 后端:构建镜像并一键启动(PG/Redis/Qdrant/MinIO/后端)
cd backend
docker compose up -d --build

# 前端:构建静态产物到 dist/
cd frontend
npm run build
```

---

## 6. 配置说明(后端 `backend/.env.example`)

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `DATABASE_URL` | `sqlite:///./data/dev.db` | 开发默认 SQLite;生产切换 PostgreSQL |
| `STORAGE_BACKEND` / `STORAGE_DIR` | `local` / `./data/storage` | 对象存储,生产可扩展 S3/OSS |
| `LLM_API_KEY` | 空 | **为空时自动使用 Mock**,OCR/识别/诊断全部离线可跑 |
| `LLM_BASE_URL` / `LLM_MODEL` | OpenAI 兼容 | 配置后自动切换真实大模型 |
| `KB_CHUNK_SIZE` / `KB_CHUNK_OVERLAP` | 512 / 64 | 知识库分块参数 |
| `JWT_SECRET` | dev 值 | 生产必须修改 |
| `SMS_MOCK_CODE` | `123456` | 非生产环境的短信验证码 |
| `SEED_ADMIN_*` | true / admin / 123456 | 启动自动创建管理员,生产请关闭或改密 |

---

## 7. 运行测试

```bash
# 后端:103 个测试(单元 + API 端到端)
cd backend
conda activate smart-cs
python -m pytest -q

# 前端:TypeScript 类型检查 + 生产构建
cd frontend
npm run build
```

---

## 8. 常见问题

- **登录失败/账号不存在**:确认后端已启动且 `.env` 中 `SEED_ADMIN_ENABLED=true`(默认),重新启动后端即可自动创建 `admin / 123456`。
- **前端接口 404 / 502**:确认后端运行在 `:8000`;前端开发代理已配置,无需手动改地址。
- **图片上传后无法预览**:本地开发由 vite 代理 `/static` 到后端,确认后端存储目录(`STORAGE_DIR`)可写。
- **需要真实 AI 效果**:在 `backend/.env` 配置 `LLM_API_KEY` 后重启后端,即从 Mock 自动切换到真实大模型。
