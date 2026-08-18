/** 诊断记录:列表 + 详情抽屉 */
import { useEffect, useState } from "react";
import {
  Button,
  Card,
  Descriptions,
  Drawer,
  Space,
  Table,
  Tag,
  Typography,
  message,
} from "antd";
import type { ColumnsType } from "antd/es/table";
import dayjs from "dayjs";
import { diagnoseApi } from "../api";
import type { DiagnoseOut } from "../types";
import DiagnosisReportView from "../components/DiagnosisReport";

export default function RecordsPage() {
  const [records, setRecords] = useState<DiagnoseOut[]>([]);
  const [total, setTotal] = useState(0);
  const [page, setPage] = useState(1);
  const [loading, setLoading] = useState(false);
  const [detail, setDetail] = useState<DiagnoseOut | null>(null);
  const [drawerOpen, setDrawerOpen] = useState(false);

  const load = async (p = page) => {
    setLoading(true);
    try {
      const data = await diagnoseApi.list(p, 20);
      setRecords(data.items);
      setTotal(data.total);
    } catch (e) {
      message.error((e as Error).message);
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    load(1);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const openDetail = async (id: number) => {
    try {
      const data = await diagnoseApi.get(id);
      setDetail(data);
      setDrawerOpen(true);
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const columns: ColumnsType<DiagnoseOut> = [
    { title: "ID", dataIndex: "diagnosis_id", width: 80 },
    {
      title: "状态",
      dataIndex: "status",
      width: 100,
      render: (v: string) => (
        <Tag color={v === "done" ? "green" : v === "failed" ? "red" : "orange"}>
          {v}
        </Tag>
      ),
    },
    { title: "故障码", dataIndex: "fault_code", width: 110 },
    {
      title: "故障概述",
      width: 260,
      render: (_, r) => r.report?.fault_summary || r.error_message || "—",
    },
    {
      title: "反馈",
      dataIndex: "feedback",
      width: 100,
      render: (v: string) =>
        v ? <Tag color={v === "helpful" ? "green" : "red"}>{v === "helpful" ? "有用" : "无用"}</Tag> : "—",
    },
    {
      title: "时间",
      dataIndex: "created_at",
      width: 180,
      render: (v?: string) => (v ? dayjs(v).format("YYYY-MM-DD HH:mm:ss") : "—"),
    },
    {
      title: "操作",
      width: 90,
      render: (_, r) => (
        <Button size="small" onClick={() => openDetail(r.diagnosis_id)}>
          详情
        </Button>
      ),
    },
  ];

  return (
    <Card title="诊断记录" className="page-card">
      <Table<DiagnoseOut>
        rowKey="diagnosis_id"
        loading={loading}
        columns={columns}
        dataSource={records}
        pagination={{
          current: page,
          pageSize: 20,
          total,
          onChange: (p) => {
            setPage(p);
            load(p);
          },
        }}
      />
      <Drawer
        title={`诊断详情 #${detail?.diagnosis_id ?? ""}`}
        width={640}
        open={drawerOpen}
        onClose={() => setDrawerOpen(false)}
      >
        {detail && (
          <Space direction="vertical" size="middle" style={{ width: "100%" }}>
            <Descriptions
              bordered
              size="small"
              column={2}
              items={[
                { key: "status", label: "状态", children: detail.status },
                { key: "code", label: "故障码", children: detail.fault_code || "—" },
                {
                  key: "time",
                  label: "时间",
                  children: detail.created_at ? dayjs(detail.created_at).format("YYYY-MM-DD HH:mm:ss") : "—",
                },
                {
                  key: "ocr",
                  label: "OCR 文本",
                  span: 2,
                  children: detail.ocr_result?.raw_text || "—",
                },
                {
                  key: "device",
                  label: "设备识别",
                  span: 2,
                  children: detail.recognition
                    ? `${detail.recognition.device_type ?? ""} ${detail.recognition.brand ?? ""} ${detail.recognition.model ?? ""}`.trim() || "—"
                    : "—",
                },
              ]}
            />
            {detail.report ? (
              <DiagnosisReportView report={detail.report} />
            ) : (
              <Typography.Text type="secondary">暂无报告</Typography.Text>
            )}
          </Space>
        )}
      </Drawer>
    </Card>
  );
}
