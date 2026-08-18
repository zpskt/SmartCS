/** 关于:展示当前账号与系统信息 */
import { Card, Descriptions, Space, Tag, Typography } from "antd";
import { useAuth } from "../auth/AuthContext";

export default function AboutPage() {
  const { user } = useAuth();
  return (
    <Space direction="vertical" size="middle" style={{ width: "100%" }}>
      <Card title="当前账号" className="page-card">
        <Descriptions
          bordered
          size="small"
          column={1}
          items={[
            { key: "username", label: "用户名", children: user?.username || "—" },
            { key: "name", label: "姓名", children: user?.name || "—" },
            { key: "phone", label: "手机号", children: user?.phone || "—" },
            {
              key: "role",
              label: "角色",
              children: user?.role === "admin" ? <Tag color="gold">管理员</Tag> : <Tag>工程师</Tag>,
            },
          ]}
        />
      </Card>
      <Card title="系统说明" className="page-card">
        <Typography.Paragraph>
          AI 售后维修智能体(Field Service AI Agent)管理后台,配套后端服务:
          FastAPI + LangGraph + RAG。
        </Typography.Paragraph>
        <Typography.Paragraph type="secondary">
          <Typography.Text code>POST /api/v1/auth/login/password</Typography.Text>
          默认账号 <Typography.Text code>admin</Typography.Text> /{" "}
          <Typography.Text code>123456</Typography.Text>,生产环境请立即修改。
        </Typography.Paragraph>
      </Card>
    </Space>
  );
}
