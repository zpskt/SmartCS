/** 多轮对话:创建会话、发送消息、展示问答 */
import { useEffect, useRef, useState } from "react";
import {
  Button,
  Card,
  Empty,
  Input,
  List,
  Space,
  Typography,
  message,
} from "antd";
import { SendOutlined } from "@ant-design/icons";
import { conversationApi } from "../api";
import type { ConversationDetail, Message } from "../types";

export default function ChatPage() {
  const [conversation, setConversation] = useState<ConversationDetail | null>(null);
  const [input, setInput] = useState("");
  const [sending, setSending] = useState(false);
  const boxRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    setTimeout(() => {
      boxRef.current?.scrollTo({ top: boxRef.current.scrollHeight });
    }, 50);
  };

  useEffect(() => {
    scrollToBottom();
  }, [conversation?.messages.length]);

  const startConversation = async () => {
    try {
      const conv = await conversationApi.create();
      setConversation({ ...conv, messages: [] });
      message.success("会话已创建");
    } catch (e) {
      message.error((e as Error).message);
    }
  };

  const send = async () => {
    const content = input.trim();
    if (!content || !conversation) return;
    setSending(true);
    setInput("");
    setConversation((prev) =>
      prev
        ? {
            ...prev,
            messages: [
              ...prev.messages,
              { id: Date.now(), role: "user", content },
            ],
          }
        : prev,
    );
    try {
      const reply = await conversationApi.send(conversation.id, content);
      setConversation((prev) =>
        prev ? { ...prev, messages: [...prev.messages, reply] } : prev,
      );
    } catch (e) {
      message.error((e as Error).message);
      setConversation((prev) =>
        prev
          ? {
              ...prev,
              messages: [
                ...prev.messages,
                {
                  id: Date.now(),
                  role: "assistant",
                  content: "生成失败,请重试",
                },
              ],
            }
          : prev,
      );
    } finally {
      setSending(false);
    }
  };

  return (
    <Card
      title="多轮对话诊断"
      className="page-card"
      extra={
        conversation ? (
          <Button onClick={startConversation}>新会话</Button>
        ) : (
          <Button type="primary" onClick={startConversation}>
            开始会话
          </Button>
        )
      }
    >
      {!conversation ? (
        <Empty description="创建一个会话,与 AI 维修助手多轮沟通" />
      ) : (
        <Space direction="vertical" size="middle" style={{ width: "100%" }}>
          <div className="chat-box" ref={boxRef}>
            {conversation.messages.map((m) => (
              <div key={m.id} className={`chat-msg ${m.role}`}>
                <div className="bubble">{m.content}</div>
              </div>
            ))}
          </div>
          <Space.Compact style={{ width: "100%" }}>
            <Input
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onPressEnter={send}
              placeholder="输入问题,例如:需要更换什么零件?"
              disabled={sending}
            />
            <Button
              type="primary"
              icon={<SendOutlined />}
              loading={sending}
              onClick={send}
            >
              发送
            </Button>
          </Space.Compact>
        </Space>
      )}
    </Card>
  );
}
