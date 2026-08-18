/** 拍照诊断:上传图片 + 故障描述 -> AI 诊断报告 */
import { useState } from "react";
import {
  Alert,
  Button,
  Card,
  Input,
  Space,
  Spin,
  Tag,
  Typography,
  Upload,
  message,
} from "antd";
import {
  CameraOutlined,
  ExperimentOutlined,
  PlusOutlined,
} from "@ant-design/icons";
import type { UploadFile } from "antd";
import { diagnoseApi, fileApi } from "../api";
import type { DiagnoseOut } from "../types";
import DiagnosisReportView from "../components/DiagnosisReport";

const { TextArea } = Input;

export default function DiagnosePage() {
  const [fileList, setFileList] = useState<UploadFile[]>([]);
  const [description, setDescription] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [result, setResult] = useState<DiagnoseOut | null>(null);

  const runDiagnose = async () => {
    if (fileList.length === 0) {
      message.warning("请先上传现场图片");
      return;
    }
    setSubmitting(true);
    setResult(null);
    try {
      // 1. 上传图片
      type OriginFile = NonNullable<UploadFile["originFileObj"]>;
      const files = fileList
        .map((f) => f.originFileObj)
        .filter((f): f is OriginFile => f != null);
      const uploaded = await fileApi.upload(files);
      const imageIds = uploaded.images.map((img) => img.id);
      // 2. 发起诊断
      const diagnosis = await diagnoseApi.create(imageIds, description);
      setResult(diagnosis);
      message.success("诊断完成");
    } catch (e) {
      message.error((e as Error).message || "诊断失败");
    } finally {
      setSubmitting(false);
    }
  };

  return (
    <Space direction="vertical" size="middle" style={{ width: "100%" }}>
      <Card title="拍照诊断" className="page-card">
        <Space direction="vertical" size="middle" style={{ width: "100%" }}>
          <Upload
            listType="picture-card"
            multiple
            maxCount={9}
            accept="image/*"
            fileList={fileList}
            beforeUpload={() => false}
            onChange={({ fileList: fl }) => setFileList(fl)}
          >
            {fileList.length >= 9 ? null : (
              <div>
                <PlusOutlined />
                <div style={{ marginTop: 8 }}>上传图片</div>
              </div>
            )}
          </Upload>
          <TextArea
            rows={3}
            maxLength={2000}
            showCount
            placeholder="描述故障现象,例如:洗衣机脱水时报 E1,排水很慢"
            value={description}
            onChange={(e) => setDescription(e.target.value)}
          />
          <Button
            type="primary"
            icon={<ExperimentOutlined />}
            size="large"
            loading={submitting}
            onClick={runDiagnose}
          >
            开始诊断
          </Button>
        </Space>
      </Card>

      {submitting && (
        <Card>
          <Spin tip="AI 正在识别并诊断中...">
            <div style={{ minHeight: 80 }} />
          </Spin>
        </Card>
      )}

      {result && (
        <Card
          title="诊断结果"
          extra={
            <Space>
              <Tag color={result.status === "done" ? "green" : "red"}>
                {result.status === "done" ? "已完成" : result.status}
              </Tag>
              {result.fault_code && <Tag color="blue">故障码 {result.fault_code}</Tag>}
            </Space>
          }
        >
          {result.status === "failed" && (
            <Alert
              type="error"
              showIcon
              message="诊断失败"
              description={result.error_message}
              style={{ marginBottom: 16 }}
            />
          )}
          {result.report ? (
            <DiagnosisReportView report={result.report} />
          ) : (
            <Typography.Text type="secondary">
              {result.status === "running"
                ? "诊断进行中,请稍后刷新查看..."
                : "暂无诊断报告"}
            </Typography.Text>
          )}
        </Card>
      )}

      {result?.status === "done" && result.report && (
        <Card title="结果反馈">
          <Space>
            <Button
              type={result.feedback === "helpful" ? "primary" : "default"}
              onClick={async () => {
                await diagnoseApi.feedback(result.diagnosis_id, "helpful");
                message.success("感谢反馈");
                setResult({ ...result, feedback: "helpful" });
              }}
            >
              有用
            </Button>
            <Button
              danger={result.feedback === "not_helpful"}
              onClick={async () => {
                await diagnoseApi.feedback(result.diagnosis_id, "not_helpful");
                message.success("已记录反馈");
                setResult({ ...result, feedback: "not_helpful" });
              }}
            >
              无用
            </Button>
          </Space>
        </Card>
      )}
    </Space>
  );
}
