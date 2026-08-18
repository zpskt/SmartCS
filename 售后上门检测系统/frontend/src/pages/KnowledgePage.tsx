/** 知识库:文档列表、入库、删除、检索 */
import { useEffect, useState } from "react";
import {
  Button,
  Card,
  Form,
  Input,
  List,
  Modal,
  Popconfirm,
  Select,
  Space,
  Table,
  Tag,
  Typography,
  message,
} from "antd";
import { DeleteOutlined, PlusOutlined, SearchOutlined } from "@ant-design/icons";
import type { ColumnsType } from "antd/es/table";
import { kbApi } from "../api";
import { useAuth } from "../auth/AuthContext";
import type { KBDocument, SearchHit } from "../types";

const { TextArea } = Input;

const DOC_TYPE_LABEL: Record<string, string> = {
  manual: "维修手册",
  fault_code_table: "故障码对照表",
  case: "案例",
};

interface IngestForm {
  title: string;
  doc_type: string;
  brand?: string;
  model?: string;
  content: string;
}

export default function KnowledgePage() {
  const { user } = useAuth();
  const isAdmin = user?.role === "admin";

  const [docs, setDocs] = useState<KBDocument[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [ingestOpen, setIngestOpen] = useState(false);
  const [ingestForm] = Form.useForm<IngestForm>();

  const [searchText, setSearchText] = useState("");
  const [searchHits, setSearchHits] = useState<SearchHit[]>([]);
  const [searching, setSearching] = useState(false);

  const loadDocs = async (p = page) => {
    setLoading(true);
    try {
      const data = await kbApi.list(p, 20);
      setDocs(data.items);
      setTotal(data.total);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    loadDocs(1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const onIngest = async (values: IngestForm) => {
    try {
      await kbApi.ingest({
        title: values.title,
        doc_type: values.doc_type,
        content: values.content,
        brand: values.brand || null,
        model: values.model || null,
      });
      message.success("文档入库成功");
      setIngestOpen(false);
      ingestForm.resetFields();
      loadDocs(1);
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const onDelete = async (id: number) => {
    try {
      await kbApi.remove(id);
      message.success("已删除");
      loadDocs(page);
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const onSearch = async () => {
    if (!searchText.trim()) {
      message.warning("请输入检索内容");
      return;
    }
    setSearching(true);
    try {
      const data = await kbApi.search({ query: searchText.trim() });
      setSearchHits(data.hits);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setSearching(false);
    }
  };

  const columns: ColumnsType<KBDocument> = [
    { title: "ID", dataIndex: "id", width: 70 },
    { title: "标题", dataIndex: "title" },
    {
      title: "类型",
      dataIndex: "doc_type",
      width: 130,
      render: (v: string) => <Tag>{DOC_TYPE_LABEL[v] || v}</Tag>,
    },
    {
      title: "品牌/型号",
      width: 160,
      render: (_, r) => [r.brand, r.model].filter(Boolean).join(" / ") || "—",
    },
    { title: "分块数", dataIndex: "chunk_count", width: 90 },
    {
      title: "状态",
      dataIndex: "status",
      width: 100,
      render: (v: string) => (
        <Tag color={v === "ready" ? "green" : v === "failed" ? "red" : "orange"}>
          {v}
        </Tag>
      ),
    },
    {
      title: "操作",
      width: 90,
      render: (_, r) =>
        isAdmin ? (
          <Popconfirm title="确认删除该文档?" onConfirm={() => onDelete(r.id)}>
            <Button danger size="small" icon={<DeleteOutlined />} />
          </Popconfirm>
        ) : null,
    },
  ];

  return (
    <Space direction="vertical" size="middle" style={{ width: "100%" }}>
      <Card
        title="知识库文档"
        className="page-card"
        extra={
          isAdmin && (
            <Button
              type="primary"
              icon={<PlusOutlined />}
              onClick={() => setIngestOpen(true)}
            >
              文档入库
            </Button>
          )
        }
      >
        <Table<KBDocument>
          rowKey="id"
          loading={loading}
          columns={columns}
          dataSource={docs}
          pagination={{
            current: page,
            pageSize: 20,
            total,
            onChange: (p) => {
              setPage(p);
              loadDocs(p);
            },
          }}
        />
      </Card>

      <Card title="知识库检索" className="page-card">
        <Space.Compact style={{ width: "100%" }}>
          <Input.Search
            placeholder="输入故障现象 / 关键词,例如:排水慢"
            value={searchText}
            onChange={(e) => setSearchText(e.target.value)}
            onSearch={onSearch}
            loading={searching}
            enterButton={
              <Button type="primary" icon={<SearchOutlined />}>
                检索
              </Button>
            }
          />
        </Space.Compact>
        {searchHits.length > 0 && (
          <List
            style={{ marginTop: 16 }}
            bordered
            size="small"
            dataSource={searchHits}
            renderItem={(hit) => (
              <List.Item>
                <Space direction="vertical" style={{ width: "100%" }}>
                  <Space>
                    <Tag color="blue">{hit.doc_title}</Tag>
                    <Typography.Text type="secondary">
                      相关度 {hit.score.toFixed(2)}
                    </Typography.Text>
                  </Space>
                  <Typography.Paragraph style={{ marginBottom: 0 }} ellipsis={{ rows: 2 }}>
                    {hit.content}
                  </Typography.Paragraph>
                </Space>
              </List.Item>
            )}
          />
        )}
      </Card>

      <Modal
        title="文档入库"
        open={ingestOpen}
        onOk={() => ingestForm.submit()}
        onCancel={() => setIngestOpen(false)}
        okText="入库"
        cancelText="取消"
        destroyOnClose
      >
        <Form form={ingestForm} layout="vertical" onFinish={onIngest}>
          <Form.Item
            name="title"
            label="文档标题"
            rules={[{ required: true, message: "请输入标题" }]}
          >
            <Input placeholder="例如:XX 洗衣机维修手册" />
          </Form.Item>
          <Form.Item
            name="doc_type"
            label="文档类型"
            initialValue="manual"
            rules={[{ required: true }]}
          >
            <Select
              options={Object.entries(DOC_TYPE_LABEL).map(([v, label]) => ({
                value: v,
                label,
              }))}
            />
          </Form.Item>
          <Space style={{ display: "flex" }} size="middle">
            <Form.Item name="brand" label="品牌">
              <Input placeholder="XX" />
            </Form.Item>
            <Form.Item name="model" label="型号">
              <Input placeholder="XX-1000" />
            </Form.Item>
          </Space>
          <Form.Item
            name="content"
            label="文档内容(纯文本;故障码表格式: 码|描述|方案,每行一条)"
            rules={[{ required: true, message: "请输入内容" }]}
          >
            <TextArea rows={8} />
          </Form.Item>
        </Form>
      </Modal>
    </Space>
  );
}
