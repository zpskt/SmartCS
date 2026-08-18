# AI 售后维修智能体系统设计文档 V1.0

| 项目名称 | AI 售后维修智能体（Field Service AI Agent） |
| --- | --- |
| 文档版本 | V1.0 |
| 编写日期 | 2026-08-18 |
| 文档状态 | 设计评审稿 |
| 文档密级 | 内部 |
| 适用范围 | 后端服务、Agent 编排、数据模型、接口定义 |

## 修订记录

| 版本 | 日期 | 修订人 | 修订说明 |
| --- | --- | --- | --- |
| V1.0 | 2026-08-18 | - | 首版：架构、模块、数据模型、接口、RAG、Agent 编排设计 |

> 本设计文档后续将持续扩展：架构图细化、API 接口完善、数据库 ER 图迭代，逐步完善至接近企业级规范。

---

## 1. 引言

### 1.1 目的

本文档定义 AI 售后维修智能体系统的技术设计，作为 V1.0（MVP）开发、测试、部署与运维的依据，并为 V1.1+ 迭代预留扩展点。

### 1.2 设计目标

- **端到端诊断**：打通「图片上传 → OCR/多模态识别 → RAG 检索 → Agent 诊断 → 方案输出」全链路；
- **可演进**：模块化设计，支持从「单次诊断」平滑演进到「多轮对话诊断 + 工单 + 案例沉淀」；
- **可控成本**：检索优先、小模型兜底、缓存高频结果，控制大模型调用成本；
- **安全合规**：数据加密、鉴权、脱敏、审计。

### 1.3 范围

覆盖 V1.0 MVP：图片上传、OCR、多模态识别、RAG 知识库、Agent 单轮诊断；同时给出 V1.1 多轮对话、工单、案例沉淀的设计预留。

---

## 2. 总体架构设计

### 2.1 架构目标

| 维度 | 目标 |
| --- | --- |
| 高内聚低耦合 | 各能力（OCR、识别、检索、诊断）独立服务 / 模块，可单独升级 |
| 异步化 | 长耗时任务（大模型、向量化）异步处理，避免阻塞 API |
| 可观测 | 全链路日志、Trace、指标监控 |
| 可扩展 | 支持新增模型厂商、新增知识库类型、新增 Agent 节点 |

### 2.2 逻辑架构

```mermaid
flowchart TB
    subgraph Client[客户端层]
        APP[手机 App]
        ADMIN[管理后台 Web]
    end

    subgraph Gateway[接入层]
        API[FastAPI 应用 / API 网关]
        AUTH[JWT 鉴权 / 限流]
    end

    subgraph Service[服务层]
        UploadSvc[文件上传服务]
        OCRSvc[OCR 服务]
        MMSvc[多模态识别服务]
        RAGSvc[RAG 检索服务]
        AgentSvc[Agent 诊断服务<br/>LangGraph]
        ConvSvc[会话 / 对话管理]
    end

    subgraph Data[数据层]
        PGSQL[(PostgreSQL 业务库)]
        VDB[(向量数据库 Qdrant/Milvus)]
        OSS[(对象存储 OSS/MinIO)]
        CACHE[(Redis 缓存/队列)]
    end

    subgraph External[外部依赖]
        LLM[大模型 API]
    end

    APP --> API
    ADMIN --> API
    API --> AUTH
    API --> UploadSvc
    API --> OCRSvc
    API --> MMSvc
    API --> RAGSvc
    API --> AgentSvc
    API --> ConvSvc

    UploadSvc --> OSS
    OCRSvc --> LLM
    MMSvc --> LLM
    RAGSvc --> VDB
    RAGSvc --> PGSQL
    AgentSvc --> LLM
    AgentSvc --> RAGSvc
    ConvSvc --> PGSQL
    ConvSvc --> CACHE
    AgentSvc --> CACHE
```

### 2.3 技术选型

| 层次 | 选型 | 说明 / 备选 |
| --- | --- | --- |
| 后端框架 | FastAPI (Python 3.11+) | 异步、自动 OpenAPI 文档；备选 NestJS |
| Agent 编排 | LangChain + LangGraph | 状态机式多步编排；备选 LlamaIndex / 自研编排 |
| 多模态 / 文本大模型 | GPT-4o 系列、Qwen-VL、GLM-4V | 多厂商接入，统一模型网关抽象 |
| OCR | PaddleOCR / 云 OCR / 多模态视觉能力 | 报错码区域检测 + 识别 |
| 向量数据库 | Qdrant / Milvus / pgvector | MVP 可用 pgvector 降复杂度，后迁移专业向量库 |
| 业务数据库 | PostgreSQL 15+ | 关系数据、JSONB 扩展 |
| 对象存储 | 阿里云 OSS / MinIO | 图片、手册原文 |
| 缓存 / 队列 | Redis | 会话缓存、任务队列（Celery / RQ / Dramatiq） |
| 部署 | Docker Compose → K8s | 云服务器 + Nginx 网关 |

### 2.4 部署架构

```mermaid
flowchart LR
    U[用户] --> N[Nginx / SLB]
    N --> A1[API 实例 1]
    N --> A2[API 实例 2]
    A1 --> P[(PostgreSQL)]
    A1 --> V[(向量库)]
    A1 --> R[(Redis)]
    A1 --> O[(OSS)]
    A1 --> W[Worker 异步任务]
    W --> P
    W --> V
    W --> LLM[大模型 API]
```

---

## 3. 核心流程设计

### 3.1 拍照诊断主流程（MVP）

```mermaid
sequenceDiagram
    participant APP as 手机 App
    participant API as FastAPI
    participant OSS as 对象存储
    participant OCR as OCR 服务
    participant MM as 多模态识别
    participant RAG as RAG 检索
    participant AGT as Agent(LangGraph)
    participant LLM as 大模型

    APP->>API: 1. 上传图片
    API->>OSS: 2. 存储原图
    OSS-->>API: 3. 返回 URL
    API-->>APP: 4. 上传成功(URL)

    APP->>API: 5. 发起诊断(图片URL+描述)
    API->>OCR: 6. 识别报错码
    OCR-->>API: 7. 报错码+置信度
    API->>MM: 8. 识别型号/零件
    MM-->>API: 9. 识别结果
    API->>RAG: 10. 检索相关知识
    RAG-->>API: 11. Top-K 文档片段
    API->>AGT: 12. 组装上下文触发诊断
    AGT->>LLM: 13. 生成结构化方案
    LLM-->>AGT: 14. 方案内容
    AGT-->>API: 15. 结构化诊断结果
    API-->>APP: 16. 返回维修方案
```

### 3.2 多轮对话诊断流程（V1.1）

```mermaid
sequenceDiagram
    participant APP as App
    participant API as API
    participant AGT as Agent(LangGraph)
    participant RAG as RAG
    participant LLM as LLM

    loop 多轮追问
        APP->>API: 发送用户消息(会话ID)
        API->>AGT: 追加消息并触发推理
        AGT->>AGT: 判断是否需要更多信息
        alt 信息不足
            AGT-->>APP: 提出追问问题
        else 可诊断
            AGT->>RAG: 检索补充知识
            AGT->>LLM: 生成诊断/步骤
            AGT-->>APP: 返回诊断结果
        end
    end
```

---

## 4. 模块详细设计

### 4.1 文件上传模块

- **流程**：App 直传或经 API 转存对象存储；生成唯一对象 Key（`images/{user_id}/{date}/{uuid}.jpg`）；图片压缩转码（限制最长边 ≤ 2048px，JPEG）；记录元数据到 `images` 表。
- **接口**：`POST /api/v1/files/upload`（multipart）。
- **设计要点**：
  - 单文件限制 20MB，单次最多 9 张；
  - 支持预签名直传（后续优化，减少 API 中转）；
  - 图片内容安全校验（敏感 / 违规内容过滤）。

### 4.2 OCR 识别模块

- **输入**：图片 URL。
- **处理**：
  1. 文字区域检测（如 PaddleOCR DB 检测）；
  2. 识别文本，输出 `{text, confidence, bbox}`；
  3. 用故障码正则规则提取候选故障码（如 `^[A-Z]{1,4}[-_ ]?\d{1,4}$`），并匹配故障码库；
  4. 返回置信度与候选列表。
- **降级**：OCR 服务异常时，将图片直接交给多模态模型视觉识别提取报错码。

### 4.3 多模态识别模块

- **输入**：图片 URL + 识别目标（设备 / 型号 / 零件）。
- **处理**：调用多模态大模型，采用结构化输出（JSON Schema 约束），输出：

```json
{
  "device_type": "洗衣机",
  "brand": "XX 品牌",
  "model": "XX-1000",
  "parts": [
    {"name": "排水泵", "confidence": 0.92, "bbox": [120, 80, 260, 180]}
  ]
}
```

- **设计要点**：prompt 内置品牌/零件词典，输出后与数据库做匹配归一化；识别结果允许人工修正后重跑检索。

### 4.4 RAG 知识库模块

- **数据来源**：维修手册（PDF/Word）、故障码对照表（Excel/CSV）、历史案例（结构化）、厂商公告。
- **入库流水线**：

```mermaid
flowchart LR
    SRC[原始文档] --> PARSE[解析: PDF/Word/表格]
    PARSE --> CLEAN[清洗/去噪/结构还原]
    CLEAN --> CHUNK[智能分块]
    CHUNK --> EMBED[向量化 Embedding]
    EMBED --> VDB[(向量库)]
    CLEAN --> META[元数据/全文索引<br/>PostgreSQL]
```

- **分块策略**：按章节标题优先，块大小 512 token、重叠 64 token；表格结构化保留；为每个 chunk 附加 `{doc_id, brand, model, fault_code, category}` 元数据，便于过滤。
- **检索策略**：
  1. 向量语义检索（Top-50）；
  2. 关键词 / 全文检索（Top-50，故障码精确匹配优先）；
  3. 融合（RRF 加权）→ Top-20；
  4. Rerank 重排 → Top-5 作为上下文。
- **溯源**：返回片段携带 `doc_id + chunk_index + 页码`，前端可跳转原文。

### 4.5 Agent 诊断模块（LangGraph）

- 采用 **StateGraph**，节点可编排、可重试、可观测。

```mermaid
stateDiagram-v2
    [*] --> 输入解析
    输入解析 --> 信息充分性判断
    信息充分性判断 --> 追问: 信息不足
    信息充分性判断 --> 检索知识: 信息充分
    追问 --> 输入解析
    检索知识 --> 生成诊断
    生成诊断 --> 结构化输出
    结构化输出 --> 反馈收集
    反馈收集 --> [*]
```

- **State 定义**（示意）：

```python
class DiagnosisState(TypedDict):
    user_id: str
    image_urls: list[str]
    ocr_result: dict | None
    recognition: dict | None
    user_input: str
    kb_contexts: list[dict]
    missing_info: list[str]
    report: dict | None
    conversation_id: str | None
```

- **节点职责**：

| 节点 | 职责 | 输入 → 输出 |
| --- | --- | --- |
| parse_input | 汇总图片识别、OCR、用户描述 | 原始输入 → 结构化特征 |
| check_info | 判断诊断所需信息是否充分 | 特征 → 追问清单 / 继续 |
| retrieve_kb | 调用 RAG 检索 | 特征 → Top-K 上下文 |
| generate_report | 大模型生成结构化方案 | 上下文 → JSON 方案 |
| format_output | 校验 / 兜底 / 落库 | 方案 → 最终响应 |

- **工具调用（Tools）**：`search_kb(fault_code, model, query)`、`get_fault_code_detail(code)`、`lookup_part(part_name)`，Agent 按需调用，支持 V1.1 扩展 `create_workorder`、`query_stock`。

### 4.6 对话管理模块（V1.0 预留 / V1.1 启用）

- `conversations` + `messages` 表存储多轮上下文；
- Redis 缓存最近 N 轮消息，避免每次全量读取；
- 会话超时策略（如 24h 无更新自动归档）；
- 支持「会话继续诊断」：新诊断可挂接到历史会话。

---

## 5. Prompt 与输出协议设计

### 5.1 系统 Prompt（示意）

```
你是资深家电售后维修专家。请基于以下信息给出维修方案：
1. 现场图片识别结果：{recognition}
2. OCR 报错码：{ocr_result}
3. 知识库检索片段（带来源）：{kb_contexts}
4. 工程师描述：{user_input}

要求：
- 仅基于知识库内容推理，知识库无法覆盖时明确说明；
- 输出 JSON：{现象, 可能原因(按概率排序), 排查步骤, 所需零件/工具, 注意事项, 参考资料}
- 步骤需具体、可执行，涉及安全操作时给出警告。
```

### 5.2 结构化输出协议

```json
{
  "fault_summary": "排水故障",
  "fault_code": "E1",
  "possible_causes": [
    {"cause": "排水泵堵塞", "probability": "high", "evidence": "故障码 E1 对应排水超时"}
  ],
  "steps": [
    {"step": 1, "action": "断电并断开排水管", "note": "注意防水"},
    {"step": 2, "action": "清理排水泵过滤网异物", "note": ""}
  ],
  "parts": [{"name": "排水泵组件", "code": "P-1001", "need_replace": false}],
  "references": [{"doc_id": "doc_001", "title": "XX洗衣机维修手册", "page": 42}],
  "confidence": "medium",
  "disclaimer": "以上建议由 AI 生成，请结合现场情况判断"
}
```

---

## 6. 数据设计

### 6.1 ER 图

```mermaid
erDiagram
    users ||--o{ diagnoses : "发起"
    users ||--o{ conversations : "拥有"
    users ||--o{ work_orders : "创建"
    images ||--o{ diagnosis_images : ""
    diagnoses ||--o{ diagnosis_images : ""
    diagnoses ||--o{ cases : "沉淀"
    conversations ||--o{ messages : "包含"
    kb_documents ||--o{ kb_chunks : "切分"
    kb_chunks ||--o{ vector_index : "向量化"
    fault_codes ||--o{ diagnoses : "命中"

    users {
        bigint id PK
        varchar phone
        varchar name
        varchar role
        varchar avatar_url
        timestamp created_at
    }
    images {
        bigint id PK
        varchar url
        varchar file_name
        int size_bytes
        varchar mime_type
        varchar checksum
        bigint created_by FK
        timestamp created_at
    }
    diagnoses {
        bigint id PK
        bigint user_id FK
        varchar fault_code
        jsonb ocr_result
        jsonb recognition_result
        jsonb report
        varchar status
        varchar feedback
        bigint conversation_id FK
        timestamp created_at
    }
    diagnosis_images {
        bigint diagnosis_id FK
        bigint image_id FK
    }
    kb_documents {
        bigint id PK
        varchar title
        varchar doc_type
        varchar source_url
        varchar status
        int chunk_count
        timestamp created_at
    }
    kb_chunks {
        bigint id PK
        bigint doc_id FK
        int chunk_index
        text content
        jsonb metadata
        varchar vector_id
    }
    vector_index {
        varchar vector_id PK
        bigint chunk_id FK
        vector embedding
    }
    fault_codes {
        bigint id PK
        varchar code
        varchar brand
        varchar model
        text description
        text solution
        bigint doc_id FK
    }
    conversations {
        bigint id PK
        bigint user_id FK
        bigint diagnosis_id FK
        varchar status
        timestamp created_at
        timestamp updated_at
    }
    messages {
        bigint id PK
        bigint conversation_id FK
        varchar role
        text content
        jsonb meta
        timestamp created_at
    }
    work_orders {
        bigint id PK
        varchar order_no
        bigint user_id FK
        bigint diagnosis_id FK
        varchar status
        varchar priority
        timestamp created_at
        timestamp finished_at
    }
    cases {
        bigint id PK
        bigint diagnosis_id FK
        bigint work_order_id FK
        varchar title
        text summary
        bigint author_id FK
        varchar status
        timestamp created_at
    }
```

### 6.2 核心表结构（DDL 摘要）

```sql
-- 用户表
CREATE TABLE users (
    id          BIGSERIAL PRIMARY KEY,
    phone       VARCHAR(20) UNIQUE NOT NULL,
    name        VARCHAR(64),
    role        VARCHAR(16) DEFAULT 'engineer',   -- engineer / admin
    avatar_url  TEXT,
    created_at  TIMESTAMPTZ DEFAULT now()
);

-- 诊断记录
CREATE TABLE diagnoses (
    id                BIGSERIAL PRIMARY KEY,
    user_id           BIGINT NOT NULL REFERENCES users(id),
    fault_code        VARCHAR(32),
    ocr_result        JSONB,
    recognition_result JSONB,
    report            JSONB,
    status            VARCHAR(16) DEFAULT 'pending',  -- pending/running/done/failed
    feedback          VARCHAR(16),                    -- helpful/not_helpful
    conversation_id   BIGINT,
    created_at        TIMESTAMPTZ DEFAULT now()
);

-- 知识库文档与分块
CREATE TABLE kb_documents (
    id          BIGSERIAL PRIMARY KEY,
    title       VARCHAR(255),
    doc_type    VARCHAR(32),   -- manual / fault_code_table / case
    source_url  TEXT,
    status      VARCHAR(16) DEFAULT 'processing',
    chunk_count INT DEFAULT 0,
    created_at  TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE kb_chunks (
    id         BIGSERIAL PRIMARY KEY,
    doc_id     BIGINT NOT NULL REFERENCES kb_documents(id),
    chunk_index INT,
    content    TEXT,
    metadata   JSONB,
    vector_id  VARCHAR(64)
);

-- 会话与消息（V1.1 启用）
CREATE TABLE conversations (
    id           BIGSERIAL PRIMARY KEY,
    user_id      BIGINT NOT NULL REFERENCES users(id),
    diagnosis_id BIGINT,
    status       VARCHAR(16) DEFAULT 'active',
    created_at   TIMESTAMPTZ DEFAULT now(),
    updated_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE messages (
    id              BIGSERIAL PRIMARY KEY,
    conversation_id BIGINT NOT NULL REFERENCES conversations(id),
    role            VARCHAR(16),   -- user / assistant / tool
    content         TEXT,
    meta            JSONB,
    created_at      TIMESTAMPTZ DEFAULT now()
);

-- 工单与案例（V1.1）
CREATE TABLE work_orders (
    id          BIGSERIAL PRIMARY KEY,
    order_no    VARCHAR(32) UNIQUE,
    user_id     BIGINT REFERENCES users(id),
    diagnosis_id BIGINT REFERENCES diagnoses(id),
    status      VARCHAR(16) DEFAULT 'pending',  -- pending/assigned/doing/done
    priority    VARCHAR(8) DEFAULT 'normal',
    created_at  TIMESTAMPTZ DEFAULT now(),
    finished_at TIMESTAMPTZ
);

CREATE TABLE cases (
    id            BIGSERIAL PRIMARY KEY,
    diagnosis_id  BIGINT REFERENCES diagnoses(id),
    work_order_id BIGINT REFERENCES work_orders(id),
    title         VARCHAR(255),
    summary       TEXT,
    author_id     BIGINT REFERENCES users(id),
    status        VARCHAR(16) DEFAULT 'draft',  -- draft/reviewing/published
    created_at    TIMESTAMPTZ DEFAULT now()
);
```

### 6.3 索引建议

- `diagnoses(user_id, created_at)`、`diagnoses(fault_code)`；
- `kb_chunks(doc_id)`、`metadata gin`；
- `messages(conversation_id, created_at)`；
- `fault_codes(code, brand, model)` 唯一组合索引；
- 向量字段使用 IVFFlat / HNSW 索引。

---

## 7. 接口设计

### 7.1 通用约定

- Base URL：`https://api.example.com/api/v1`
- 认证：`Authorization: Bearer <JWT>`（登录接口除外）
- 数据格式：`Content-Type: application/json`；上传接口使用 `multipart/form-data`
- 统一响应：

```json
{
  "code": 0,
  "message": "ok",
  "data": {}
}
```

- 错误码：`0` 成功；`40001` 参数错误；`40101` 未登录 / Token 过期；`40301` 无权限；`50001` 服务内部错误；`50301` 第三方模型服务不可用。

### 7.2 接口列表

| 模块 | 方法 | 路径 | 说明 | 阶段 |
| --- | --- | --- | --- | --- |
| 认证 | POST | /auth/login | 手机号验证码登录 | MVP |
| 认证 | POST | /auth/refresh | 刷新 Token | MVP |
| 文件 | POST | /files/upload | 上传图片（单/多张） | MVP |
| 诊断 | POST | /diagnose | 发起拍照诊断（同步或异步） | MVP |
| 诊断 | GET | /diagnose/{id} | 查询诊断结果 | MVP |
| 诊断 | POST | /diagnose/{id}/feedback | 提交结果反馈 | MVP |
| OCR | POST | /diagnose/ocr | 单独执行 OCR 识别 | MVP |
| 识别 | POST | /diagnose/recognize | 单独执行多模态识别 | MVP |
| 知识库 | POST | /kb/search | 语义检索知识库 | MVP |
| 知识库 | POST | /kb/documents | 上传/导入手册 | MVP |
| 知识库 | GET | /kb/documents/{id} | 查询文档入库状态 | MVP |
| 会话 | POST | /conversations | 创建会话（V1.1） | V1.1 |
| 会话 | POST | /conversations/{id}/messages | 发送消息（多轮） | V1.1 |
| 会话 | GET | /conversations/{id} | 查询会话与消息 | V1.1 |
| 工单 | POST | /work-orders | 创建工单（V1.1） | V1.1 |
| 工单 | GET | /work-orders/{id} | 查询工单 | V1.1 |
| 案例 | POST | /cases | 沉淀案例（V1.1） | V1.1 |
| 案例 | GET | /cases | 案例列表 / 检索 | V1.1 |

### 7.3 接口详述（示例）

#### POST /auth/login

```json
// 请求
{ "phone": "13800000000", "code": "123456", "device_id": "uuid" }

// 响应
{
  "code": 0,
  "data": {
    "access_token": "eyJhbGci...",
    "expires_in": 7200,
    "user": { "id": 1, "name": "张工", "role": "engineer" }
  }
}
```

#### POST /files/upload

```
请求: multipart/form-data, files=image1, image2...
响应:
{
  "code": 0,
  "data": {
    "images": [
      { "image_id": 101, "url": "https://oss.../images/1/20260818/xx.jpg", "width": 1024, "height": 768 }
    ]
  }
}
```

#### POST /diagnose

```json
// 请求
{
  "image_ids": [101, 102],
  "user_input": "洗衣机脱水时报 E1，排水很慢",
  "conversation_id": null
}

// 响应（同步模式）
{
  "code": 0,
  "data": {
    "diagnosis_id": 5001,
    "status": "done",
    "ocr_result": { "fault_code": "E1", "confidence": 0.93 },
    "recognition": { "device_type": "洗衣机", "brand": "XX", "model": "XX-1000" },
    "report": {
      "fault_summary": "排水故障",
      "possible_causes": [ { "cause": "排水泵堵塞", "probability": "high" } ],
      "steps": [ { "step": 1, "action": "断电并清理排水泵过滤网", "note": "注意防水" } ],
      "parts": [ { "name": "排水泵组件", "code": "P-1001" } ],
      "references": [ { "doc_id": "doc_001", "title": "XX洗衣机维修手册", "page": 42 } ],
      "confidence": "medium"
    }
  }
}
```

> 说明：耗时较长时可改为异步模式 —— `POST /diagnose` 返回 `status=running` 与 `diagnosis_id`，前端轮询 `GET /diagnose/{id}`，或通过 WebSocket / SSE 推送结果。

---

## 8. 知识库与向量检索设计

### 8.1 数据处理流水线

1. **文档解析**：PDF（pdfplumber / PyMuPDF）、Word（python-docx）、Excel 故障码表（openpyxl）、网页/公告（crawler）；
2. **清洗**：去页眉页脚、OCR 扫描件二次识别、表格结构化；
3. **分块**：按标题层级切分，块大小 512 token、重叠 64 token，表格独立保留；
4. **向量化**：Embedding 模型（如 text-embedding-3 / bge-m3），写入向量库并同步 PostgreSQL 元数据；
5. **增量更新**：文档版本号 + 定时重建 / 增量入库。

### 8.2 检索策略（Hybrid + Rerank）

```mermaid
flowchart LR
    Q[问题/故障码] --> VEC[向量检索 Top50]
    Q --> KEY[关键词/全文检索 Top50]
    Q --> FC[故障码精确匹配]
    VEC --> FUSE[RRF 融合]
    KEY --> FUSE
    FC --> FUSE
    FUSE --> RERANK[Rerank 重排 Top5]
    RERANK --> CTX[组装 LLM 上下文]
```

- 元数据过滤：按 `brand / model / fault_code / category` 预过滤，缩小检索空间；
- Rerank：使用 cross-encoder 模型（如 bge-reranker）对候选重排；
- 兜底：命中故障码精确匹配时直接优先返回故障码对照表内容。

### 8.3 评估

- 构建评估集：`{query, fault_code, expected_doc_ids, expected_answer}`；
- 指标：Recall@K、MRR、Answer Correctness；
- 每轮知识库更新后跑回归评估，保证检索质量不下降。

---

## 9. 安全与合规设计

| 类别 | 措施 |
| --- | --- |
| 传输安全 | 全链路 HTTPS；对象存储私有读 + 预签名 URL |
| 认证授权 | JWT + 刷新机制；角色权限（engineer/admin）；接口级 RBAC |
| 数据安全 | 敏感图片脱敏 / 打码后才允许二次使用；日志不记录完整图片内容 |
| 第三方模型 | API Key 仅存服务端 Secret 管理；调用审计；数据不用于模型训练（默认设置） |
| 输入输出安全 | Prompt 注入防护（系统指令隔离、用户输入转义）；内容安全审核 |
| 限流防刷 | Redis 令牌桶限流；验证码发送频率限制 |
| 合规 | 用户协议 + 隐私政策；支持账号注销与数据删除；维修数据授权使用 |

---

## 10. 性能与容量设计

| 指标 | 目标 |
| --- | --- |
| 上传吞吐 | 100 并发上传，单图 ≤ 3s 返回 URL |
| 识别耗时 | OCR + 多模态识别合计 ≤ 10s（异步并行） |
| 检索耗时 | P95 ≤ 2s |
| 诊断端到端 | P95 ≤ 30s |
| 容量 | 支持 1000 活跃工程师，日均诊断 5000 次 |

优化手段：识别与检索并行执行；诊断结果缓存（相同 fault_code + model 组合）；大模型流式返回；热点知识预加载。

---

## 11. 测试方案

| 层级 | 范围 | 工具 |
| --- | --- | --- |
| 单元测试 | OCR 正则、分块、Prompt 组装、工具函数 | pytest |
| 接口测试 | 全部 API 的契约与异常场景 | pytest + httpx |
| Agent 测试 | LangGraph 节点流转、工具调用、状态回滚 | pytest + 模拟 LLM |
| RAG 评估 | 检索质量回归 | 自建 Eval Set + ragas |
| 端到端测试 | 拍照诊断全流程、多轮对话 | Playwright（Web）/ Appium（App） |
| 性能测试 | 上传、检索、诊断压测 | Locust |
| 安全测试 | 越权、注入、限流 | OWASP 检查 + 渗透 |

---

## 12. 开发计划与里程碑

| 周次 | 模块 | 里程碑 |
| --- | --- | --- |
| 第 1 周 | 项目骨架、FastAPI、鉴权、文件上传 | 上传接口可用 |
| 第 2 周 | OCR、多模态识别接入 | 识别接口可用 |
| 第 3 周 | 知识库解析入库、RAG 检索 | 检索服务可用 |
| 第 4 周 | Agent 诊断编排、结构化输出 | 端到端 Demo |
| 第 5 周 | 多轮对话（LangGraph）、会话管理 | 多轮诊断可用 |
| 第 6 周 | 测试、性能优化、Demo 准备 | V1.0 MVP 发布 |

### 迭代节奏

- 每日站会同步进度；每周 Sprint 评审 + 演示；
- 每两周跑一次 RAG 评估回归；
- 每完成一个模块即补充接口测试与文档。

---

## 13. 运维与监控

- **日志**：结构化日志（JSON），请求 ID 贯穿全链路；
- **监控**：API 延迟/错误率、大模型调用成本与成功率、检索命中率、队列积压；
- **告警**：P95 超阈值、错误率 > 1%、模型供应商不可用；
- **发布**：蓝绿 / 灰度发布，配置中心管理模型供应商切换与 Prompt 版本；
- **成本控制**：模型调用配额、缓存命中率看板、降级开关（如关闭多模态仅用 OCR）。

---

## 14. 后续演进（V1.1+）

| 版本 | 内容 | 关键设计变更 |
| --- | --- | --- |
| V1.1 | 多轮对话、工单、库存对接、案例沉淀 | 会话表启用、Agent Tools 扩展、工单状态机、案例审核流 |
| V1.2 | IoT 接入、AR 远程指导、语音 | 设备数据通道、流媒体、ASR/TTS 接入 |
| V1.3 | 行业扩展（工业/汽车/IT 设备） | 多知识库租户隔离、行业模板化、评估体系完善 |

**扩展点预留**：
- Agent 节点可插拔（注册式节点工厂）；
- 模型网关统一抽象，支持多厂商路由与成本分配；
- 知识库按租户/品类隔离，为多行业扩展做准备。

---

## 附录 A：目录结构建议（后端）

```text
backend/
├── app/
│   ├── main.py                 # FastAPI 入口
│   ├── core/                   # 配置、安全、日志
│   ├── api/                    # 路由层（auth/files/diagnose/kb/...）
│   ├── schemas/                # Pydantic 模型
│   ├── services/               # 业务服务（ocr/recognize/rag/agent/...）
│   ├── agent/                  # LangGraph 状态图、节点、工具、Prompt
│   ├── repositories/           # 数据访问层
│   └── models/                 # ORM 模型
├── worker/                     # 异步任务（入库、向量化、诊断）
├── tests/                      # 单元/接口/Agent/RAG 测试
├── docker-compose.yml
└── pyproject.toml
```
