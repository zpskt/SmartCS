/** 后台布局:侧边导航 + 顶部用户区。 */
import {
  BulbOutlined,
  ExperimentOutlined,
  MessageOutlined,
  ReadOutlined,
  LogoutOutlined,
  UserOutlined,
} from "@ant-design/icons";
import { Avatar, Dropdown, Layout, Menu, Space, Typography } from "antd";
import { Outlet, useLocation, useNavigate } from "react-router-dom";
import { useAuth } from "../auth/AuthContext";

const { Header, Sider, Content } = Layout;

const MENU_ITEMS = [
  { key: "/", icon: <ExperimentOutlined />, label: "拍照诊断" },
  { key: "/kb", icon: <ReadOutlined />, label: "知识库" },
  { key: "/records", icon: <BulbOutlined />, label: "诊断记录" },
  { key: "/chat", icon: <MessageOutlined />, label: "多轮对话" },
  { key: "/about", icon: <UserOutlined />, label: "关于" },
];

export default function AppLayout() {
  const navigate = useNavigate();
  const location = useLocation();
  const { user, logout } = useAuth();

  const selectedKey =
    MENU_ITEMS.find((m) => m.key !== "/" && location.pathname.startsWith(m.key))
      ?.key ?? "/";

  const userMenu = {
    items: [
      {
        key: "logout",
        icon: <LogoutOutlined />,
        label: "退出登录",
        onClick: () => {
          logout();
          navigate("/login");
        },
      },
    ],
  };

  return (
    <Layout className="app-layout">
      <Sider breakpoint="lg" collapsedWidth={64}>
        <div className="app-logo">AI 售后维修智能体</div>
        <Menu
          theme="dark"
          mode="inline"
          selectedKeys={[selectedKey]}
          items={MENU_ITEMS}
          onClick={({ key }) => navigate(key)}
        />
      </Sider>
      <Layout>
        <Header
          style={{
            background: "#fff",
            padding: "0 24px",
            display: "flex",
            justifyContent: "flex-end",
            alignItems: "center",
          }}
        >
          <Dropdown menu={userMenu} placement="bottomRight">
            <Space style={{ cursor: "pointer" }}>
              <Avatar size="small" icon={<UserOutlined />} />
              <Typography.Text>
                {user?.name || user?.username || user?.phone}
                <Typography.Text type="secondary" style={{ marginLeft: 8 }}>
                  ({user?.role === "admin" ? "管理员" : "工程师"})
                </Typography.Text>
              </Typography.Text>
            </Space>
          </Dropdown>
        </Header>
        <Content style={{ margin: 16 }}>
          <Outlet />
        </Content>
      </Layout>
    </Layout>
  );
}
