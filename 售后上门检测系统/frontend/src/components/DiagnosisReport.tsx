/** 诊断报告展示组件(诊断页/记录详情复用)。 */
import {
  Alert,
  Descriptions,
  List,
  Space,
  Steps,
  Tag,
  Typography,
} from "antd";
import {
  CheckCircleOutlined,
  ExclamationCircleOutlined,
} from "@ant-design/icons";
import type { DiagnosisReport } from "../types";

const PROB_COLOR: Record<string, string> = {
  high: "red",
  medium: "orange",
  low: "blue",
};
const CONF_LABEL: Record<string, string> = {
  high: "高",
  medium: "中",
  low: "低",
  unknown: "未知",
};

export default function DiagnosisReportView({
  report,
}: {
  report: DiagnosisReport;
}) {
  return (
    <Space direction="vertical" size="middle" style={{ width: "100%" }}>
      <Alert
        type="warning"
        showIcon
        message={report.disclaimer}
      />

      <Descriptions
        bordered
        size="small"
        column={2}
        items={[
          { key: "summary", label: "故障概述", span: 2, children: report.fault_summary || "—" },
          { key: "code", label: "故障码", children: report.fault_code || "—" },
          {
            key: "confidence",
            label: "置信度",
            children: (
              <Tag color={CONF_LABEL[report.confidence] ? undefined : "default"}>
                {CONF_LABEL[report.confidence] || report.confidence}
              </Tag>
            ),
          },
        ]}
      />

      {report.questions && report.questions.length > 0 && (
        <div className="report-question">
          <Space direction="vertical">
            <Typography.Text strong>
              <ExclamationCircleOutlined /> 需要进一步确认
            </Typography.Text>
            {report.questions.map((q) => (
              <div key={q}>· {q}</div>
            ))}
          </Space>
        </div>
      )}

      {report.possible_causes?.length > 0 && (
        <List
          header={<Typography.Text strong>可能原因(按概率排序)</Typography.Text>}
          bordered
          size="small"
          dataSource={report.possible_causes}
          renderItem={(c) => (
            <List.Item>
              <Space>
                {c.probability && (
                  <Tag color={PROB_COLOR[c.probability]}>{c.probability}</Tag>
                )}
                <span>{c.cause}</span>
                {c.evidence && (
                  <Typography.Text type="secondary">({c.evidence})</Typography.Text>
                )}
              </Space>
            </List.Item>
          )}
        />
      )}

      {report.steps?.length > 0 && (
        <Steps
          direction="vertical"
          size="small"
          current={report.steps.length}
          items={report.steps.map((s) => ({
            title: s.action,
            description: s.note || undefined,
          }))}
        />
      )}

      {report.parts?.length > 0 && (
        <List
          header={<Typography.Text strong>可能涉及零件</Typography.Text>}
          bordered
          size="small"
          dataSource={report.parts}
          renderItem={(p) => (
            <List.Item>
              <Space>
                {p.need_replace ? (
                  <Tag color="red">
                    <CheckCircleOutlined /> 建议更换
                  </Tag>
                ) : (
                  <Tag>维修</Tag>
                )}
                <span>{p.name}</span>
                {p.code && (
                  <Typography.Text code>{p.code}</Typography.Text>
                )}
              </Space>
            </List.Item>
          )}
        />
      )}

      {report.references?.length > 0 && (
        <List
          header={<Typography.Text strong>参考资料</Typography.Text>}
          bordered
          size="small"
          dataSource={report.references}
          renderItem={(r) => (
            <List.Item>
              {r.title}
              {r.page != null && (
                <Typography.Text type="secondary"> 第 {r.page} 页</Typography.Text>
              )}
            </List.Item>
          )}
        />
      )}
    </Space>
  );
}
