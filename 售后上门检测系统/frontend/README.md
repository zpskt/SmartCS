# AI 售后维修智能体 · 管理后台前端

配套后端 [`../backend`](../backend) 的管理后台,技术栈:Vite + React 18 + TypeScript + Ant Design 5 + React Router + Axios。

## 功能页面

| 页面 | 路由 | 说明 |
| --- | --- | --- |
| 登录 | `/login` | 账号密码登录,默认账号 `admin / 123456` |
| 拍照诊断 | `/` | 上传现场图片(≤9 张)+ 故障描述 → AI 诊断报告(原因/步骤/零件/资料),支持结果反馈 |
| 知识库 | `/kb` | 文档列表 / 入库(管理员)/ 删除(管理员)/ 语义检索 |
| 诊断记录 | `/records` | 诊断历史列表与详情 |
| 多轮对话 | `/chat` | 创建会话,与 AI 维修助手多轮问答 |
| 关于 | `/about` | 当前账号与系统信息 |

## 快速开始

```bash
cd frontend
npm install
npm run dev       # http://localhost:5173
```

开发代理已配置:`/api`、`/static` 均转发到 `http://localhost:8000`,需先启动后端:

```bash
cd ../backend
conda activate smart-cs      # 或自行创建 venv
uvicorn app.main:app --reload --port 8000
```

## 构建与部署

```bash
npm run build     # 产物在 dist/,可用 nginx 托管并反向代理 /api、/static 到后端
npm run preview   # 本地预览构建产物
```

## 目录结构

```text
frontend/
├── src/
│   ├── api/            # axios 封装(client.ts)与各业务接口(index.ts)
│   ├── auth/           # 登录态上下文 + 路由守卫
│   ├── components/     # 布局、诊断报告组件
│   ├── pages/          # 登录 / 诊断 / 知识库 / 记录 / 对话 / 关于
│   ├── types.ts        # 与后端 schemas 对齐的类型
│   ├── App.tsx         # 路由
│   └── main.tsx        # 入口
├── vite.config.ts      # 开发代理
└── package.json
```

## 说明

- 登录态持久化于 `localStorage`(access_token / refresh_token / user);401 自动清除并跳转登录页。
- 所有接口走统一响应 `{code, message, data}`,非 0 code 统一弹出错误提示。
- 默认管理员由后端启动时自动创建(`admin / 123456`),生产环境请修改后端 `SEED_ADMIN_PASSWORD` 或关闭 `SEED_ADMIN_ENABLED`。
